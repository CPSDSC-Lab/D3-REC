"""
D3-REC Interactive Gradio Demo (Hugging Face Spaces ZeroGPU / CPU & Local / Colab).

Launch locally or in Colab:
    python app.py
    python app.py --share
"""

from __future__ import annotations

import argparse
import os
import gradio as gr
import torch

from demo import (
    DEFAULT_CHECKPOINT,
    DEFAULT_CONFIG,
    ensure_checkpoint,
    load_d3rec_model,
    predict_single,
    render_results,
)

# Optional Hugging Face Spaces ZeroGPU support (transparent no-op on CPU / local GPU)
try:
    import spaces  # type: ignore

    _gpu_decorator = spaces.GPU(duration=60)
except Exception:

    def _gpu_decorator(fn):
        return fn


_MODEL_CACHE = {"model": None, "device": None}


def _get_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if _MODEL_CACHE["model"] is None:
        ckpt_path = ensure_checkpoint(
            checkpoint_path=os.environ.get("D3REC_CHECKPOINT", DEFAULT_CHECKPOINT),
            hf_repo_id=os.environ.get("D3REC_HF_REPO", "").strip() or None,
        )
        model, loaded_dev = load_d3rec_model(ckpt_path, DEFAULT_CONFIG, device=device)
        _MODEL_CACHE["model"] = model
        _MODEL_CACHE["device"] = loaded_dev
    elif _MODEL_CACHE["device"] != device:
        _MODEL_CACHE["model"] = _MODEL_CACHE["model"].to(device)
        _MODEL_CACHE["device"] = device
    return _MODEL_CACHE["model"], _MODEL_CACHE["device"]


@_gpu_decorator
def run_d3rec_demo(
    image,
    prompt_a: str,
    prompt_b: str,
    mode_label: str,
    calib_a: float,
    threshold1: float,
    threshold2: float,
):
    if image is None:
        raise gr.Error("Please upload an image first.")
    if not prompt_a or not prompt_a.strip():
        raise gr.Error("Please enter at least Query A (e.g., 'gray car').")

    model, device = _get_model()
    mode = "dagger" if "D3-REC†" in mode_label else "direct"

    res_a = predict_single(
        model,
        image,
        prompt_a,
        device=device,
        mode=mode,
        calib_a=calib_a,
        threshold1=threshold1,
        threshold2=threshold2,
    )

    res_b = None
    if prompt_b and prompt_b.strip():
        res_b = predict_single(
            model,
            image,
            prompt_b,
            device=device,
            mode=mode,
            calib_a=calib_a,
            threshold1=threshold1,
            threshold2=threshold2,
        )

    vis_img = render_results(res_a, res_b)

    lines = [
        f"### Results (`{mode_label}` on `{device.upper()}`)",
        f"- **Query A** (`{res_a['prompt']}`): **Count = `{res_a['det_count']}`** (Class-density integral: `{res_a['density_count']:.2f}`)",
    ]
    if res_b is not None:
        gap_det = abs(res_a["det_count"] - res_b["det_count"])
        gap_den = abs(res_a["density_count"] - res_b["density_count"])
        lines.append(
            f"- **Query B** (`{res_b['prompt']}`): **Count = `{res_b['det_count']}`** (Class-density integral: `{res_b['density_count']:.2f}`)"
        )
        lines.append(
            f"- **Same-Image Attribute Gap**: `|Count_A - Count_B| = {gap_det}` (Density gap: `{gap_den:.2f}`)"
        )

    return vis_img, "\n".join(lines)


def build_interface():
    with gr.Blocks(title="D3-REC (AAAI 2027) — Referring Expression Counting") as demo:
        gr.Markdown(
            """
            # D3-REC: Decoupled Density Guidance for Referring Expression Counting *(AAAI 2027)*
            Upload an image and enter a fine-grained referring expression (**Query A**).
            Optionally enter a contrasting attribute expression (**Query B**) on the **same image**
            (e.g., `gray car` vs. `black car`, `person sitting` vs. `person standing`) to inspect
            how **D3-REC** separates object-center localization ($D^{\\text{cls}}$, *WHERE*) from
            attribute-conditioned activation ($D^{\\text{attr}}$, *WHICH*) on a shared density scale.

            [GitHub Repository](https://github.com/CPSDSC-Lab/D3-REC) ·
            [Pretrained Weights (v1.0.0)](https://github.com/CPSDSC-Lab/D3-REC/releases/tag/v1.0.0)
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                inp_img = gr.Image(type="pil", label="Input Image")
                inp_a = gr.Textbox(label="Query A (required)", placeholder="e.g., gray car")
                inp_b = gr.Textbox(
                    label="Query B (optional, for same-image attribute contrast)",
                    placeholder="e.g., black car (leave blank for single-query mode)",
                )
                inp_mode = gr.Radio(
                    choices=[
                        "D3-REC† (Density-calibrated top-k, default)",
                        "D3-REC (Direct decoder)",
                    ],
                    value="D3-REC† (Density-calibrated top-k, default)",
                    label="Counting Mode",
                )
                with gr.Accordion("Advanced Settings", open=False):
                    inp_calib_a = gr.Slider(
                        0.8, 1.4, value=1.10, step=0.05, label="D3-REC† Calibration Scale (a)"
                    )
                    inp_t1 = gr.Slider(0.05, 0.60, value=0.25, step=0.05, label="Global Threshold (t1)")
                    inp_t2 = gr.Slider(0.05, 0.70, value=0.35, step=0.05, label="Token Threshold (t2)")
                run_btn = gr.Button("Run D3-REC", variant="primary")

            with gr.Column(scale=2):
                out_img = gr.Image(type="pil", label="Localization & Dual-Density Maps")
                out_md = gr.Markdown()

        run_btn.click(
            fn=run_d3rec_demo,
            inputs=[inp_img, inp_a, inp_b, inp_mode, inp_calib_a, inp_t1, inp_t2],
            outputs=[out_img, out_md],
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="Launch D3-REC Gradio demo.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--share", action="store_true", help="Create a public Gradio share link (useful in Colab)"
    )
    args = parser.parse_args()

    demo = build_interface()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
