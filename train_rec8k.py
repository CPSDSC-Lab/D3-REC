import os
import sys
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
GDDINO_DIR = os.path.join(ROOT_DIR, "GroundingDINO")
if GDDINO_DIR not in sys.path:
    sys.path.insert(0, GDDINO_DIR)
import torch
import numpy as np
import copy
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from groundingdino.util.base_api import infer_config_overrides_from_checkpoint, load_model, threshold
import os
import numpy as np
from datetime import datetime

from utils.processor import DataProcessor
from utils.criterion import SetCriterion, L2Loss, SetRegContrastiveCriterion
from utils.image_loader import get_loader
from tqdm import tqdm
from utils.util import visualize_and_save_points, visualize_density_map
from utils.trainer_rec import *
import random
device = 'cuda' if torch.cuda.is_available() else 'cpu'
import argparse

parser = argparse.ArgumentParser()
## training setting
parser.add_argument("--epochs", default=20, type=int, help="training epochs")
parser.add_argument("--un_epochs", default=15, type=int, help="epoches")
parser.add_argument("--batch", default=1, type=int, help="batch size")
parser.add_argument("--seed", default=314, type=int, help="batch size")
parser.add_argument("--scale", default=1000, type=int, help="batch size")

parser.add_argument("--lr", default=1e-4, type=float, help="initial learning rate")
parser.add_argument("--weight_decay", default=0.0001, type=float, help="weight decay")
parser.add_argument("--localization_weight", default=1., type=float, help="localization weight")
parser.add_argument("--regression_weight", default=1., type=float, help="regression weight")
parser.add_argument("--step_size", default=20, type=int, help="step size for StepLR")
parser.add_argument("--density_warmup", action='store_true', help="warm up for density feature")
parser.add_argument("--warmup_ignore_localization", action='store_true', help="warm up for density feature")
parser.add_argument("--warmup_epoch", default=1, type=int, help="warm up epoch")
parser.add_argument("--resume", default="", type=str, help="checkpoint path for resume training")

## model setting 
parser.add_argument('--config', default="./GroundingDINO/groundingdino/config/GroundingDINO_SwinT_density_guide.py", type=str, help='model config path')
parser.add_argument('--pretrain_model', default="./weights/groundingdino_swint_ogc.pth", type=str, help='pretrained checkpoint path')
parser.add_argument('--data_root', default=None, type=str, help='REC-8K dataset root (defaults to REC8K_ROOT or ./datasets/rec-8k)')
parser.add_argument('--density_dir', default=None, type=str, help='REC-8K density map directory (defaults to <data_root>/density_maps)')
parser.add_argument('--load_mode', default="train", type=str, help='loading mode')
parser.add_argument('--prompt_detach', action='store_true', help="if detach the prompt and density feature")

## saving setting
parser.add_argument("--stats_dir", default="./outputs/rec8k_train", type=str, help='stats directory')

## test setting 
parser.add_argument("--pred_num_judge", default=650, type=int, help='patch threshold')
parser.add_argument("--threshold1", default=0.25, type=float, help='threshold for localization')
parser.add_argument("--threshold2", default=0.35, type=float, help='threshold for localization')

# === 三项创新开关 ===
parser.add_argument('--use_ddg', action='store_true', default=False,
                    help='Enable Decoupled Density Guidance')
parser.add_argument('--use_adm', action='store_true', default=False,
                    help='Enable Attribute Decomposition Module')
parser.add_argument('--use_sdpr', action='store_true', default=False,
                    help='Enable SD Prior Density Refinement')

# === 新增损失权重 ===
parser.add_argument('--lambda_attr', type=float, default=0.3,
                    help='Weight for attribute density loss (DDG)')
parser.add_argument('--lambda_adm', type=float, default=0.05,
                    help='Weight for ADM auxiliary loss')
parser.add_argument('--lambda_sd_kl', type=float, default=0.1,
                    help='Weight for SD KL divergence loss (SDPR)')
parser.add_argument('--lambda_count_consistency', type=float, default=0.5,
                    help='Weight for count consistency loss')

# === SD注意力图 ===
parser.add_argument('--sd_attn_dir', type=str, default=None,
                    help='Directory of precomputed SD attention maps')

# === ADM参数 ===
parser.add_argument('--num_attr_slots', type=int, default=4,
                    help='Number of attribute slots in ADM')

args = parser.parse_args()

print(args)


def _has_module_keys(state_dict, prefix):
    return any(k.startswith(prefix) for k in state_dict.keys())

""" seed fix """
seed_value = args.seed
random.seed(seed_value)
np.random.seed(seed_value)
torch.manual_seed(seed_value)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed_value)
    torch.cuda.manual_seed_all(seed_value)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

""" data """
processor = DataProcessor(data_root=args.data_root)
annotations = processor.annotations

BATCH_SIZE = args.batch
train_loader = get_loader(processor, 'train', BATCH_SIZE, sd_attn_dir=args.sd_attn_dir, density_dir=args.density_dir)
val_loader = get_loader(processor, 'val', BATCH_SIZE, sd_attn_dir=args.sd_attn_dir, density_dir=args.density_dir)
test_loader = get_loader(processor, 'test', BATCH_SIZE, sd_attn_dir=args.sd_attn_dir, density_dir=args.density_dir)

loaders = {'train': train_loader, 'val': val_loader, 'test': test_loader}
print("Data loaded!")
print(f"Current batch size: {BATCH_SIZE}")
print(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)} | Test: {len(test_loader.dataset)}")


""" model"""
CONFIG_PATH = args.config
CHECKPOINT_PATH =args.pretrain_model
inferred_overrides = infer_config_overrides_from_checkpoint(CHECKPOINT_PATH)
resolved_use_ddg = inferred_overrides.get("use_ddg", False) or args.use_ddg or args.use_sdpr
resolved_use_sdpr = inferred_overrides.get("use_sdpr", False) or args.use_sdpr
config_overrides = {
    "use_ddg": resolved_use_ddg,
    "use_adm": args.use_adm,
    "use_sdpr": resolved_use_sdpr,
    "num_attr_slots": args.num_attr_slots,
    "anno_path": processor.anno_file,
}
print(
    f"Resolved switches -> inferred(ddg={inferred_overrides.get('use_ddg', False)}, "
    f"sdpr={inferred_overrides.get('use_sdpr', False)}), "
    f"final(ddg={resolved_use_ddg}, adm={args.use_adm}, sdpr={resolved_use_sdpr})"
)
if args.use_sdpr and not inferred_overrides.get("use_sdpr", False):
    print("Warning: checkpoint does not contain SDPR parameters; SDPR branch will be newly initialized.")
args.use_ddg = resolved_use_ddg
args.use_sdpr = resolved_use_sdpr
model = load_model(CONFIG_PATH, CHECKPOINT_PATH, mode=args.load_mode, config_overrides=config_overrides)
model = model.to(device)
model.transformer.query_detach = args.prompt_detach
model_keys = model.state_dict()
has_ddg_keys = _has_module_keys(model_keys, "transformer.dual_density_regressor.")
has_sdpr_keys = _has_module_keys(model_keys, "transformer.dual_density_regressor.sdpr.")
has_adm_keys = _has_module_keys(model_keys, "adm.")
if args.use_ddg and not has_ddg_keys:
    raise RuntimeError("DDG is enabled but model architecture has no dual_density_regressor parameters.")
if args.use_sdpr and not has_sdpr_keys:
    raise RuntimeError("SDPR is enabled but model architecture has no SDPR parameters.")
if args.use_adm and not has_adm_keys:
    raise RuntimeError("ADM is enabled but model architecture has no ADM parameters.")
print(f"Model architecture check -> ddg_keys={has_ddg_keys}, sdpr_keys={has_sdpr_keys}, adm_keys={has_adm_keys}")

# freeze encoders
for param in model.backbone.parameters():
    param.requires_grad = False
for param in model.bert.parameters():
    param.requires_grad = False


""" criterion """
criterion_localization = SetCriterion(
    use_ddg=args.use_ddg,
    use_adm=args.use_adm,
    use_sdpr=args.use_sdpr,
    lambda_attr=args.lambda_attr,
    lambda_adm=args.lambda_adm,
    lambda_sd_kl=args.lambda_sd_kl,
    lambda_count_consistency=args.lambda_count_consistency,
)
criterion_counting = L2Loss()
# criterion_contrastive_regression = SetRegContrastiveCriterion()

optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size)


# main 
## TODO: 我们猜想，按照这个趋势，其实压根没收敛，很明显regression还可以继续下降。 
## 可能同时训练两个目标所需要的训练时间就是会更久。

## TODO: 增加恢复训练的设置。

'''
这个是设置实验保存的位置，设置的是文件夹
'''
stats_dir = args.stats_dir
os.makedirs(stats_dir, exist_ok=True)

stats_file = f"{stats_dir}/stats.txt"
stats = list()

print(f"Saving stats to {stats_file}")

best_f1 = -1
best_model = copy.deepcopy(model)
save_every_epoch = False
best_mae = 1000
start_epoch = 0

resume_path = args.resume if args.resume else os.path.join(stats_dir, "last_checkpoint.pth")
if os.path.exists(resume_path):
    print(f"Resuming from checkpoint: {resume_path}")
    checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
    resume_incompat = model.load_state_dict(checkpoint["model"], strict=False)
    missing_count = len(resume_incompat.missing_keys)
    unexpected_count = len(resume_incompat.unexpected_keys)
    if missing_count > 0 or unexpected_count > 0:
        print(f"Resume key mismatch -> missing={missing_count}, unexpected={unexpected_count}")
    if args.use_ddg:
        miss_ddg = [k for k in resume_incompat.missing_keys if k.startswith("transformer.dual_density_regressor.")]
        if len(miss_ddg) > 0:
            raise RuntimeError("Resume checkpoint is incompatible with DDG-enabled model.")
    if args.use_sdpr:
        miss_sdpr = [k for k in resume_incompat.missing_keys if k.startswith("transformer.dual_density_regressor.sdpr.")]
        if len(miss_sdpr) > 0:
            raise RuntimeError("Resume checkpoint is incompatible with SDPR-enabled model.")
    if args.use_adm:
        miss_adm = [k for k in resume_incompat.missing_keys if k.startswith("adm.")]
        if len(miss_adm) > 0:
            raise RuntimeError("Resume checkpoint is incompatible with ADM-enabled model.")
    model = model.to(device)
    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    start_epoch = checkpoint.get("epoch", -1) + 1
    best_mae = checkpoint.get("best_mae", best_mae)
    best_f1 = checkpoint.get("best_f1", best_f1)
    if "best_model" in checkpoint and checkpoint["best_model"] is not None:
        best_model.load_state_dict(checkpoint["best_model"], strict=False)
        best_model = best_model.to(device)
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"])
    if "cuda_rng_state_all" in checkpoint and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
    print(f"Resume start epoch: {start_epoch}")

need_write_header = (not os.path.exists(stats_file)) or os.path.getsize(stats_file) == 0
if need_write_header:
    with open(stats_file, 'a') as f:
        header = ['train_mae', 'train_rmse', 'train_TP', 'train_FP', 'train_FN', 'train_precision', 'train_recall', 'train_f1', 'train_regression_mae','train_regression_rmse', 
                  '||', 'val_mae', 'val_rmse', 'val_TP', 'val_FP', 'val_FN', 'val_precision', 'val_recall', 'val_f1', 'val_regression_mae','val_regression_rmse',
                  '||', 'test_mae', 'test_rmse', 'test_TP', 'test_FP', 'test_FN', 'test_precision', 'test_recall', 'test_f1', 'test_regression_mae','test_regression_rmse']
        f.write("%s\n" % ' | '.join(header))


model.transformer.density_warmup = args.density_warmup

localization_weight = args.localization_weight
localization_regression = args.regression_weight

for epoch in range(start_epoch, args.epochs):
    if epoch == args.un_epochs:
        model.transformer.query_detach = True
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size)
    if epoch == args.warmup_epoch:
        model.transformer.density_warmup = False
        
    if model.transformer.density_warmup and args.warmup_ignore_localization:
        args.localization_weight = 0.
    else:
        args.localization_weight = localization_weight
        
    # print(model.transformer.density_warmup)
    # print(args.localization_weight)
    
    model.transformer.density_warmup
    train_mae, train_rmse, train_TP, train_FP, train_FN, train_precision, train_recall, train_f1, train_mae_regression, train_rmse_regression = train(
        model, loaders, optimizer, scheduler, annotations, args, epoch=epoch, criterion_localization=criterion_localization
    )
    val_mae, val_rmse, val_TP, val_FP, val_FN, val_precision, val_recall, val_f1, val_mae_regression, val_rmse_regression = eval_fn('val', model, loaders, annotations, args)
    # test_mae, test_rmse, test_TP, test_FP, test_FN, test_precision, test_recall, test_f1, test_mae_regression, test_rmse_regression = eval_fn('test', model, loaders, annotations, args)
    # print(f"test MAE: {test_mae:5.2f}, RMSE: {test_rmse:5.2f}, TP: {test_TP}, FP: {test_FP}, FN: {test_FN}, precision: {test_precision:5.2f}, recall: {test_recall:5.2f}, f1: {test_f1:5.2f}, mae_regression: {test_mae_regression:5.2f}, mae_regression: {test_rmse_regression:5.2f}")
    # write to stats file
    line_inference = [0,0,0,0,0, 0,0,0, "||", 0,0,0,0,0, 0,0,0, "||", val_mae, val_rmse, val_TP, val_FP, val_FN, val_precision, val_recall, val_f1, val_mae_regression, val_rmse_regression]
    with open(stats_file, 'a') as f:
        s = line_inference
        for i, x in enumerate(s):
            if type(x) != str:
                s[i] = str(round(x,4))
        f.write("%s\n" % ' | '.join(s))
        
    if best_mae > val_mae:
        best_mae = val_mae
        print(f"New best mae: {best_mae}")
        best_model = copy.deepcopy(model)

    stats.append([train_mae, train_rmse, train_TP, train_FP, train_FN, train_precision, train_recall, train_f1,train_mae_regression, train_rmse_regression,
                   "||", val_mae, val_rmse, val_TP, val_FP, val_FN, val_precision, val_recall, val_f1,val_mae_regression, val_rmse_regression,
                     "||", 0,0,0,0,0, 0,0,0])

    with open(stats_file, 'a') as f:
        s = stats[-1]
        for i, x in enumerate(s):
            if type(x) != str:
                s[i] = str(round(x,4))
        f.write("%s\n" % ' | '.join(s))

    checkpoint_state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_mae": best_mae,
        "best_f1": best_f1,
        "best_model": best_model.state_dict() if best_model is not None else None,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    last_checkpoint_name = f'{stats_dir}/last_checkpoint.pth'
    torch.save(checkpoint_state, last_checkpoint_name)

last_model_name = f'{stats_dir}/last_model.pth'
torch.save({"model": model.state_dict()}, last_model_name)

model_name = f'{stats_dir}/model.pth'
torch.save({"model": best_model.state_dict()}, model_name)


# Inference on test set
print(f"Inference on test set using best model: {model_name}")
model = load_model(CONFIG_PATH, model_name, mode='test', config_overrides=config_overrides)
model = model.to(device)
test_mae, test_rmse, test_TP, test_FP, test_FN, test_precision, test_recall, test_f1, test_mae_regression, test_rmse_regression = eval_fn('test', model, loaders, annotations, args)
print(f"test MAE: {test_mae:5.2f}, RMSE: {test_rmse:5.2f}, TP: {test_TP}, FP: {test_FP}, FN: {test_FN}, precision: {test_precision:5.2f}, recall: {test_recall:5.2f}, f1: {test_f1:5.2f}, mae_regression: {test_mae_regression:5.2f}, mae_regression: {test_rmse_regression:5.2f}")
# write to stats file
line_inference = [0,0,0,0,0, 0,0,0, "||", 0,0,0,0,0, 0,0,0, "||", test_mae, test_rmse, test_TP, test_FP, test_FN, test_precision, test_recall, test_f1, test_mae_regression, test_rmse_regression]
with open(stats_file, 'a') as f:
    s = line_inference
    for i, x in enumerate(s):
        if type(x) != str:
            s[i] = str(round(x,4))
    f.write("%s\n" % ' | '.join(s))
