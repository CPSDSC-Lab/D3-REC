import argparse
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "GroundingDINO"))
from groundingdino.util.base_api import load_model
from utils.evaluation import save_metrics, set_seed
from utils import tester_fsc
from utils.image_loader_fsc147 import get_fsc_loader


def main():
    parser = argparse.ArgumentParser(description="Evaluate D3-REC on FSC-147.")
    parser.add_argument("--seed", type=int, default=314, help="random seed")
    parser.add_argument("--scale", type=float, default=1000, help="density normalization factor")
    parser.add_argument(
        "--config",
        default="./GroundingDINO/groundingdino/config/GroundingDINO_SwinT_density_guide.py",
        type=str,
        help="model config path",
    )
    parser.add_argument(
        "--pretrain_model", default="./weights/d3rec_fsc147_final.pth", type=str, help="checkpoint path"
    )
    parser.add_argument(
        "--load_mode", default="test", type=str, choices=["val", "test"], help="evaluation split"
    )
    parser.add_argument("--stats_dir", default="./outputs/fsc147_eval", type=str, help="stats directory")
    parser.add_argument(
        "--pred_num_judge",
        default=500,
        type=int,
        help="split when initial det count is greater than this threshold in eval_reproduce",
    )
    parser.add_argument("--threshold", default=0.35, type=float, help="threshold for localization")
    parser.add_argument(
        "--dense_threshold", default=0.25, type=float, help="threshold for dense images in eval_reproduce"
    )
    parser.add_argument(
        "--split_rows", default=3, type=int, help="grid split rows for dense images in eval_reproduce"
    )
    parser.add_argument(
        "--split_cols", default=3, type=int, help="grid split cols for dense images in eval_reproduce"
    )
    parser.add_argument(
        "--split_overlap",
        default=0.1,
        type=float,
        help="overlap ratio applied on each crop side in eval_reproduce",
    )
    parser.add_argument(
        "--dedup_radius_px",
        default=6.0,
        type=float,
        help="deduplicate merged crop predictions by center distance in pixels",
    )
    parser.add_argument(
        "--eval_impl",
        default="eval_reproduce",
        type=str,
        choices=["eval_fn", "eval_reproduce", "eval_fn_dagger", "eval_fn_dagger_calibrated"],
        help="evaluation implementation",
    )
    parser.add_argument(
        "--dagger_calib_a", default=1.0, type=float, help="calibration scale for FSC dagger top-k"
    )
    parser.add_argument(
        "--dagger_calib_b", default=0.0, type=float, help="calibration bias for FSC dagger top-k"
    )
    args = parser.parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    split = args.load_mode
    loaders = {split: get_fsc_loader(split)}
    model = load_model(args.config, args.pretrain_model, device=device).to(device)
    if args.eval_impl == "eval_fn":
        metrics = tester_fsc.eval(split, model, loaders, args)
    elif args.eval_impl == "eval_reproduce":
        metrics = tester_fsc.eval_reproduce(split, model, loaders, args)
    else:
        calibrated = args.eval_impl == "eval_fn_dagger_calibrated"
        metrics = tester_fsc.eval_dagger(
            split,
            model,
            loaders,
            args,
            calib_a=args.dagger_calib_a if calibrated else 1.0,
            calib_b=args.dagger_calib_b if calibrated else 0.0,
        )
    save_metrics(args.stats_dir, "test_stats.txt", split, args.eval_impl, metrics)


if __name__ == "__main__":
    main()
