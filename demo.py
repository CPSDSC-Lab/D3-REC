"""
D3-REC Single-Image & Paired-Attribute Contrast Demo (CLI + Reusable API).

Paper:
    D3-REC: Decoupled Density Guidance with Attribute Decomposition and
    Diffusion Prior for Referring Expression Counting (AAAI 2027)

Examples:
    # Single-query counting + dual-density visualization
    python demo.py --image photo.jpg --prompt "red car" --out result.png

    # Same-image paired attribute contrast (shared density scale)
    python demo.py --image parking.jpg --prompt "gray car" --prompt_b "black car" --out compare.png
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from typing import Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
GDDINO_DIR = os.path.join(ROOT_DIR, "GroundingDINO")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if GDDINO_DIR not in sys.path:
    sys.path.insert(0, GDDINO_DIR)

import groundingdino.datasets.transforms as T
from groundingdino.util.base_api import (
    infer_config_overrides_from_checkpoint,
    load_model,
    preprocess_caption,
)

DEFAULT_CONFIG = os.path.join(
    ROOT_DIR,
    "GroundingDINO",
    "groundingdino",
    "config",
    "GroundingDINO_SwinT_density_guide.py",
)
DEFAULT_CHECKPOINT = os.path.join(ROOT_DIR, "weights", "d3rec_rec8k_final.pth")
DEFAULT_SHA256 = "f05f536df80016fef35b2387e0718535cc378e0c75edfe9e3b93a912ef5fe3c2"
DEFAULT_RELEASE_URL = "https://github.com/CPSDSC-Lab/D3-REC/releases/download/v1.0.0/d3rec_rec8k_final.pth"


def ensure_checkpoint(
    checkpoint_path: str = DEFAULT_CHECKPOINT,
    hf_repo_id: Optional[str] = None,
    hf_filename: str = "d3rec_rec8k_final.pth",
    download_url: Optional[str] = None,
) -> str:
    """Return an existing local checkpoint path, downloading automatically if absent."""
    if checkpoint_path and os.path.isfile(checkpoint_path):
        return checkpoint_path

    hf_repo_id = hf_repo_id or os.environ.get("D3REC_HF_REPO", "").strip() or None
    if hf_repo_id:
        try:
            from huggingface_hub import hf_hub_download

            os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
            print(f"Downloading {hf_filename} from Hugging Face Hub ({hf_repo_id})...")
            return hf_hub_download(
                repo_id=hf_repo_id,
                filename=hf_filename,
                local_dir=os.path.dirname(os.path.abspath(checkpoint_path)),
            )
        except Exception as exc:
            print(f"HF Hub download unavailable ({exc}); falling back to direct URL...")

    url = download_url or os.environ.get("D3REC_WEIGHT_URL", DEFAULT_RELEASE_URL)
    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
    tmp_path = checkpoint_path + ".downloading"
    print(f"Downloading checkpoint from {url} -> {checkpoint_path} ...")
    urllib.request.urlretrieve(url, tmp_path)
    if url == DEFAULT_RELEASE_URL:
        with open(tmp_path, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != DEFAULT_SHA256:
            raise ValueError("The checkpoint download failed SHA-256 verification.")
    os.replace(tmp_path, checkpoint_path)
    return checkpoint_path


def load_d3rec_model(
    checkpoint_path: str = DEFAULT_CHECKPOINT,
    config_path: str = DEFAULT_CONFIG,
    device: Optional[str] = None,
):
    """Load D3-REC with architecture switches automatically inferred from checkpoint."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    inferred = infer_config_overrides_from_checkpoint(checkpoint_path)
    overrides = {
        "use_ddg": inferred.get("use_ddg", True),
        "use_adm": inferred.get("use_adm", True),
        "num_attr_slots": 4,
    }
    model = load_model(
        config_path,
        checkpoint_path,
        device=device,
        config_overrides=overrides,
    )
    model = model.to(device)
    model.eval()
    return model, device


def preprocess_pil_image(pil_image: Image.Image) -> Tuple[np.ndarray, torch.Tensor]:
    """Match GroundingDINO inference preprocessing on an in-memory PIL image."""
    image_rgb = pil_image.convert("RGB")
    transform = T.Compose(
        [
            T.Resize(800, max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    image_np = np.asarray(image_rgb)
    image_tensor, _ = transform(image_rgb, None)
    return image_np, image_tensor


def _select_boxes_direct(
    outputs: Dict[str, torch.Tensor],
    caption: str,
    tokenizer,
    threshold1: float = 0.25,
    threshold2: float = 0.35,
) -> Tuple[torch.Tensor, torch.Tensor]:
    prediction_logits = outputs["pred_logits"].detach().cpu().sigmoid()[0]
    prediction_boxes = outputs["pred_boxes"].detach().cpu()[0]
    tokenized = tokenizer(caption)
    input_ids = tokenized["input_ids"]
    dot_positions = np.where(np.array(input_ids) == 1012)[0]
    end_idx = int(dot_positions[-1]) if len(dot_positions) > 0 else len(input_ids) - 1

    mask1 = prediction_logits[:, 0].gt(float(threshold1))
    if end_idx > 1:
        mask2 = prediction_logits[:, 1:end_idx].gt(float(threshold2)).all(dim=1)
        mask = mask1 & mask2
    else:
        mask = mask1

    boxes = prediction_boxes[mask]
    scores = prediction_logits[mask].max(dim=1)[0] if boxes.numel() > 0 else prediction_logits[:0, 0]
    return boxes, scores


def _select_boxes_dagger(
    outputs: Dict[str, torch.Tensor],
    caption: str,
    tokenizer,
    density_count: float,
    calib_a: float = 1.10,
    calib_b: float = 0.0,
    threshold1: float = 0.25,
    threshold2: float = 0.35,
    k_min: int = 0,
    k_max: int = 900,
) -> Tuple[torch.Tensor, torch.Tensor]:
    prediction_logits = outputs["pred_logits"].detach().cpu().sigmoid()[0]
    prediction_boxes = outputs["pred_boxes"].detach().cpu()[0]
    tokenized = tokenizer(caption)
    input_ids = tokenized["input_ids"]
    dot_positions = np.where(np.array(input_ids) == 1012)[0]
    end_idx = int(dot_positions[-1]) if len(dot_positions) > 0 else len(input_ids) - 1

    if end_idx > 1:
        logits = torch.mean(prediction_logits[:, 1:end_idx], dim=1)
        mask = prediction_logits[:, 0].gt(float(threshold1)) & prediction_logits[:, 1:end_idx].gt(
            float(threshold2)
        ).all(dim=1)
    else:
        logits = prediction_logits[:, 0]
        mask = prediction_logits[:, 0].gt(float(threshold1))

    cand_boxes = prediction_boxes[mask]
    cand_logits = logits[mask]
    if cand_logits.numel() == 0:
        cand_boxes = prediction_boxes
        cand_logits = logits

    topk = int(round(calib_a * float(density_count) + calib_b))
    topk = max(int(k_min), min(int(k_max), topk))
    topk = min(topk, int(cand_logits.numel()))
    if topk <= 0:
        return cand_boxes[:0], cand_logits[:0]
    _, indices = torch.topk(cand_logits.reshape(-1), topk, dim=0)
    return cand_boxes.index_select(0, indices), cand_logits.index_select(0, indices)


@torch.no_grad()
def predict_single(
    model,
    pil_image: Image.Image,
    prompt: str,
    device: str = "cpu",
    mode: str = "dagger",
    calib_a: float = 1.10,
    calib_b: float = 0.0,
    threshold1: float = 0.25,
    threshold2: float = 0.35,
    scale: float = 1000.0,
) -> Dict[str, object]:
    """Run D3-REC inference on a single image + referring expression."""
    prompt_clean = prompt.strip()
    if not prompt_clean:
        raise ValueError("Prompt must be non-empty.")

    image_np, image_tensor = preprocess_pil_image(pil_image)
    h, w = image_np.shape[:2]
    caption_proc = preprocess_caption(prompt_clean)

    outputs = model(image_tensor.unsqueeze(0).to(device), captions=[caption_proc])
    cls_density = outputs["density"].detach().float().cpu()  # (1, 1, H', W')
    density_count = float(cls_density.sum().item() / scale)

    cls_up = F.interpolate(cls_density, size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()
    cls_up = np.maximum(cls_up, 0.0)

    if "attr_density" in outputs and outputs["attr_density"] is not None:
        attr_density = outputs["attr_density"].detach().float().cpu()
        attr_up = F.interpolate(attr_density, size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()
        attr_up = np.maximum(attr_up, 0.0)
    else:
        attr_up = np.zeros_like(cls_up)

    if mode == "dagger":
        boxes, scores = _select_boxes_dagger(
            outputs,
            caption_proc,
            model.tokenizer,
            density_count,
            calib_a=calib_a,
            calib_b=calib_b,
            threshold1=threshold1,
            threshold2=threshold2,
        )
    else:
        boxes, scores = _select_boxes_direct(
            outputs,
            caption_proc,
            model.tokenizer,
            threshold1=threshold1,
            threshold2=threshold2,
        )

    boxes_np = boxes.numpy()
    points_xy = np.zeros((len(boxes_np), 2), dtype=np.float32)
    if len(boxes_np) > 0:
        points_xy[:, 0] = boxes_np[:, 0] * w
        points_xy[:, 1] = boxes_np[:, 1] * h

    return {
        "prompt": prompt_clean,
        "mode": mode,
        "det_count": int(len(points_xy)),
        "density_count": density_count,
        "points_xy": points_xy,
        "scores": scores.numpy(),
        "cls_map": cls_up,
        "attr_map": attr_up,
        "image_np": image_np,
    }


def _blend_density_overlay(image_np: np.ndarray, density_map: np.ndarray, norm: PowerNorm) -> np.ndarray:
    """Overlay density heatmap onto a dimmed image using the paper's inferno palette."""
    img_f = image_np.astype(np.float32) / 255.0
    bg = img_f * 0.34
    val = np.clip(norm(density_map), 0.0, 1.0)
    heat = plt.get_cmap("inferno")(val)[..., :3].astype(np.float32)
    alpha = np.clip(0.12 + 0.85 * (val**0.75), 0.0, 0.95)[..., None]
    out = bg * (1.0 - alpha) + heat * alpha
    return np.clip(out, 0.0, 1.0)


def _fig_to_pil(fig) -> Image.Image:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    img = Image.fromarray(buf[..., :3].copy())
    plt.close(fig)
    return img


def render_results(
    res_a: Dict[str, object],
    res_b: Optional[Dict[str, object]] = None,
) -> Image.Image:
    """Render a 1x3 (single query) or 2x3 (paired contrast) visualization as a PIL image."""
    rows = [res_a] if res_b is None else [res_a, res_b]
    vmax = max(
        1e-6,
        max(float(max(r["cls_map"].max(), r["attr_map"].max())) for r in rows),
    )
    norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=vmax)

    n_rows = len(rows)
    img_h, img_w = rows[0]["image_np"].shape[:2]
    aspect = max(0.45, min(1.5, float(img_h) / max(1.0, float(img_w))))
    panel_w = 3.75
    panel_h = panel_w * aspect
    fig_h = max(2.8, n_rows * panel_h + (0.65 if n_rows == 1 else 0.95))
    fig = plt.figure(figsize=(12.2, fig_h), dpi=160, facecolor="white")
    gs = fig.add_gridspec(
        n_rows,
        4,
        left=0.015,
        right=0.925,
        top=1.0 - (0.42 / fig_h),
        bottom=0.12 / fig_h,
        width_ratios=[1, 1, 1, 0.032],
        wspace=0.045,
        hspace=0.08,
    )

    col_titles = [
        "Predicted Object Centers",
        r"Class Density $D^{\mathrm{cls}}$ (WHERE)",
        r"Attribute Density $D^{\mathrm{attr}}$ (WHICH)",
    ]
    badge_kw = dict(
        fontsize=9.0,
        color="white",
        va="top",
        ha="left",
        zorder=10,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#141414", alpha=0.88, edgecolor="none"),
    )

    for r_idx, res in enumerate(rows):
        img_np = res["image_np"]
        pts = res["points_xy"]
        axes = [fig.add_subplot(gs[r_idx, c]) for c in range(3)]

        axes[0].imshow(img_np)
        if len(pts) > 0:
            axes[0].scatter(
                pts[:, 0],
                pts[:, 1],
                s=22,
                c="#ff2a2a",
                edgecolors="white",
                linewidths=0.6,
                zorder=5,
            )
        axes[1].imshow(_blend_density_overlay(img_np, res["cls_map"], norm))
        axes[2].imshow(_blend_density_overlay(img_np, res["attr_map"], norm))

        axes[0].text(
            0.02,
            0.96,
            f'"{res["prompt"]}" | Count = {res["det_count"]}',
            transform=axes[0].transAxes,
            **badge_kw,
        )
        axes[1].text(
            0.02,
            0.96,
            f"Density integral = {res['density_count']:.2f}",
            transform=axes[1].transAxes,
            **badge_kw,
        )
        axes[2].text(
            0.02,
            0.96,
            "Attribute-conditioned map",
            transform=axes[2].transAxes,
            **badge_kw,
        )

        for c_idx, ax in enumerate(axes):
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=11, fontweight="bold", pad=6)
            for spine in ax.spines.values():
                spine.set_edgecolor("#444444")
                spine.set_linewidth(0.7)

    sm = plt.cm.ScalarMappable(cmap="inferno", norm=norm)
    sm.set_array([])
    cax = fig.add_subplot(gs[:, 3])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.ax.tick_params(labelsize=8.5)
    cbar.set_label(r"Density (shared, $\gamma=0.5$)", fontsize=9.5, labelpad=4)

    return _fig_to_pil(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="D3-REC single-image and paired-attribute demo.")
    parser.add_argument("--image", type=str, required=True, help="Input image path")
    parser.add_argument("--prompt", type=str, required=True, help="Primary referring expression")
    parser.add_argument(
        "--prompt_b", type=str, default="", help="Optional contrasting expression on the same image"
    )
    parser.add_argument(
        "--checkpoint", type=str, default=DEFAULT_CHECKPOINT, help="Path to d3rec_rec8k_final.pth"
    )
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG, help="Model config path")
    parser.add_argument(
        "--mode", type=str, default="dagger", choices=["dagger", "direct"], help="Counting mode"
    )
    parser.add_argument("--calib_a", type=float, default=1.10, help="Calibration scale for D3-REC†")
    parser.add_argument("--threshold1", type=float, default=0.25, help="Global threshold")
    parser.add_argument("--threshold2", type=float, default=0.35, help="Token threshold")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (auto-detected if omitted)")
    parser.add_argument("--out", type=str, default="d3rec_demo_output.png", help="Output visualization path")
    return parser.parse_args()


def main():
    args = parse_args()
    ckpt_path = ensure_checkpoint(args.checkpoint)
    model, device = load_d3rec_model(ckpt_path, args.config, device=args.device)
    pil_img = Image.open(args.image).convert("RGB")

    res_a = predict_single(
        model,
        pil_img,
        args.prompt,
        device=device,
        mode=args.mode,
        calib_a=args.calib_a,
        threshold1=args.threshold1,
        threshold2=args.threshold2,
    )
    print(
        f'[Query A] "{res_a["prompt"]}" -> count={res_a["det_count"]}, density_integral={res_a["density_count"]:.2f}'
    )

    res_b = None
    if args.prompt_b.strip():
        res_b = predict_single(
            model,
            pil_img,
            args.prompt_b,
            device=device,
            mode=args.mode,
            calib_a=args.calib_a,
            threshold1=args.threshold1,
            threshold2=args.threshold2,
        )
        print(
            f'[Query B] "{res_b["prompt"]}" -> count={res_b["det_count"]}, density_integral={res_b["density_count"]:.2f}'
        )
        print(
            f"[Contrast] |Count_A - Count_B| = {abs(res_a['det_count'] - res_b['det_count'])} (density gap = {abs(res_a['density_count'] - res_b['density_count']):.2f})"
        )

    vis = render_results(res_a, res_b)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    vis.save(args.out)
    print(f"Saved visualization -> {args.out}")


if __name__ == "__main__":
    main()
