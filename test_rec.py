import argparse
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "GroundingDINO"))
from groundingdino.util.base_api import load_model
from utils.evaluation import save_metrics, set_seed
from groundingdino.util.base_api import infer_config_overrides_from_checkpoint
from utils.image_loader import get_loader
from utils.processor import DataProcessor
from utils import tester_rec


def main():
    parser = argparse.ArgumentParser(description="Evaluate D3-REC on REC-8K.")
    parser.add_argument("--seed", type=int, default=314, help="random seed")
    parser.add_argument("--scale", type=float, default=1000, help="density normalization factor")
    parser.add_argument(
        "--config",
        default="./GroundingDINO/groundingdino/config/GroundingDINO_SwinT_density_guide.py",
        type=str,
        help="model config path",
    )
    parser.add_argument(
        "--pretrain_model", default="./weights/d3rec_rec8k_final.pth", type=str, help="checkpoint path"
    )
    parser.add_argument(
        "--data_root",
        default=None,
        type=str,
        help="REC-8K dataset root (defaults to REC8K_ROOT or ./datasets/rec-8k)",
    )
    parser.add_argument(
        "--density_dir",
        default=None,
        type=str,
        help="REC-8K density map directory (defaults to <data_root>/density_maps)",
    )
    parser.add_argument("--use_ddg", action="store_true", default=False, help="override to enable DDG")
    parser.add_argument("--use_adm", action="store_true", default=False, help="override to enable ADM")
    parser.add_argument("--num_attr_slots", type=int, default=4, help="number of ADM slots")
    parser.add_argument("--stats_dir", default="./outputs/rec8k_eval", type=str, help="stats directory")
    parser.add_argument("--threshold1", default=0.25, type=float, help="threshold for localization")
    parser.add_argument("--threshold2", default=0.35, type=float, help="threshold for localization")
    parser.add_argument(
        "--eval_split", default="test", type=str, choices=["val", "test"], help="evaluation split"
    )
    parser.add_argument(
        "--eval_impl",
        default="eval_fn_dagger",
        type=str,
        choices=["eval_fn", "eval_fn_dagger", "eval_fn_dagger_calibrated"],
        help="evaluation implementation",
    )
    parser.add_argument(
        "--dagger_calib_a", default=1.0, type=float, help="calibration scale for calibrated dagger top-k"
    )
    parser.add_argument(
        "--dagger_calib_b", default=0.0, type=float, help="calibration bias for calibrated dagger top-k"
    )
    parser.add_argument("--support_k_min", default=1, type=int, help="min dynamic topk")
    parser.add_argument("--support_k_max", default=900, type=int, help="max dynamic topk")
    args = parser.parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = DataProcessor(data_root=args.data_root)
    loader = get_loader(processor, args.eval_split, density_dir=args.density_dir)
    config = infer_config_overrides_from_checkpoint(args.pretrain_model)
    config["use_ddg"] |= args.use_ddg
    config["use_adm"] |= args.use_adm
    config["num_attr_slots"] = args.num_attr_slots
    config["anno_path"] = processor.anno_file
    model = load_model(args.config, args.pretrain_model, device=device, config_overrides=config).to(device)

    evaluate = getattr(tester_rec, args.eval_impl)
    metrics = evaluate(args.eval_split, model, {args.eval_split: loader}, processor.annotations, args)
    save_metrics(args.stats_dir, "stats.txt", args.eval_split, args.eval_impl, metrics)


if __name__ == "__main__":
    main()
