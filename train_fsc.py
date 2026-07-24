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
from groundingdino.util.base_api import load_model, threshold, threshold_box
import os
import numpy as np
from datetime import datetime

from utils.processor import DataProcessor
from utils.criterion import SetCriterion, L2Loss, SetRegContrastiveCriterion
from utils.image_loader import get_loader
from utils.image_loader_fsc147 import get_fsc_loader
from tqdm import tqdm
from utils.util import visualize_and_save_points, visualize_density_map
from utils.trainer_fsc import *
import random
device = 'cuda' if torch.cuda.is_available() else 'cpu'
import argparse

parser = argparse.ArgumentParser()
## training setting
parser.add_argument("--epochs", default=20, type=int, help="fine-tuning epochs")
parser.add_argument("--un_epochs", default=-1, type=int, help="unfreeze backbone/bert at this epoch index; set -1 to keep frozen")
parser.add_argument("--batch", default=4, type=int, help="batch size")
parser.add_argument("--seed", default=314, type=int, help="batch size")
parser.add_argument("--scale", default=1000, type=int, help="batch size")

parser.add_argument("--lr", default=1e-5, type=float, help="init lr")
parser.add_argument("--weight_decay", default=0.0001, type=float, help="weight decay")
parser.add_argument("--lr_gamma", default=0.5, type=float, help="gamma for StepLR")
parser.add_argument("--backbone_lr_mult", default=0.2, type=float, help="lr multiplier for backbone after unfreeze")
parser.add_argument("--bert_lr_mult", default=0.2, type=float, help="lr multiplier for bert after unfreeze")
parser.add_argument("--localization_weight", default=1., type=float, help="localization weight")
parser.add_argument("--regression_weight", default=1., type=float, help="regression weight")
parser.add_argument("--step_size", default=10, type=int, help="step size for StepLR")
parser.add_argument("--density_warmup", action='store_true', help="warm up for density feature")
parser.add_argument("--warmup_ignore_localization", action='store_true', help="warm up for density feature")
parser.add_argument("--warmup_epoch", default=1, type=int, help="warm up epoch")

## model setting 
parser.add_argument('--config', default="./GroundingDINO/groundingdino/config/GroundingDINO_SwinT_density_guide.py", type=str, help='pretrain pth')
parser.add_argument('--pretrain_model', default="/root/autodl-tmp/weights/groundingdino_swint_ogc.pth", type=str, help='pretrain pth')
parser.add_argument('--load_mode', default="train", type=str, help='loading mode')
parser.add_argument('--prompt_detach', action='store_true', help="if detach the prompt and density feature")
parser.add_argument('--resume', action='store_true', help='resume training from checkpoint')
parser.add_argument('--resume_ckpt', default="", type=str, help='checkpoint path for resuming; defaults to <stats_dir>/last_model.pth')

## saving setting
parser.add_argument("--stats_dir", default="./exp/fsc147_debug/fsc_147_debug_1", type=str, help='stats directory')

## test setting 
parser.add_argument("--pred_num_judge", default=10000, type=int, help='patch threshold')
parser.add_argument("--threshold", default=0.3, type=float, help='threshold for localization')

## augmentation setting
parser.add_argument("--horizon_flip",  action='store_true', help="if horizon flip")
parser.add_argument("--horizon_flip_prob", default=0.5, type=float, help='probality for horizon flip')
parser.add_argument("--vertical_flip",  action='store_true', help="if vertical flip")
parser.add_argument("--vertical_flip_prob", default=0.5, type=float, help='probality for vertical flip')

args = parser.parse_args()
print(args)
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
processor = DataProcessor()
annotations = processor.annotations

BATCH_SIZE_FSC = args.batch
train_loader = get_fsc_loader('train', BATCH_SIZE_FSC, args)
val_loader = get_fsc_loader('val', 1, args)
test_loader = get_fsc_loader('test', 1, args)

loaders = {'train': train_loader, 'val': val_loader, 'test': test_loader}
print("Data loaded!")
print(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)} | Test: {len(test_loader.dataset)}")


""" model"""
CONFIG_PATH = args.config
CHECKPOINT_PATH = args.pretrain_model
model = load_model(CONFIG_PATH, CHECKPOINT_PATH, mode=args.load_mode)
model = model.to(device)

model.transformer.query_detach = args.prompt_detach

# freeze encoders
for param in model.backbone.parameters():
    param.requires_grad = False
for param in model.bert.parameters():
    param.requires_grad = False


""" criterion """
# lr = optimizer.param_groups[0]['lr'] 查看当前的学习率
backbone_params = list(model.backbone.parameters())
bert_params = list(model.bert.parameters())
frozen_param_ids = set(id(p) for p in backbone_params + bert_params)
head_params = [p for p in model.parameters() if id(p) not in frozen_param_ids]

optimizer = torch.optim.AdamW(
    [
        {"params": head_params, "lr": args.lr},
        {"params": backbone_params, "lr": args.lr * args.backbone_lr_mult},
        {"params": bert_params, "lr": args.lr * args.bert_lr_mult},
    ],
    weight_decay=args.weight_decay,
)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.lr_gamma)

stats_dir = args.stats_dir
os.makedirs(stats_dir, exist_ok=True)

stats_file = f"{stats_dir}/stats.txt"
stats = list()

print(f"Saving stats to {stats_file}")

with open(stats_file, 'a') as f:
    header = ['train_mae', 'train_rmse', 'train_TP', 'train_FP', 'train_FN', 'train_precision', 'train_recall', 'train_f1', 'train_regression_mae','train_regression_rmse', 
              '||', 'val_mae', 'val_rmse', 'val_TP', 'val_FP', 'val_FN', 'val_precision', 'val_recall', 'val_f1', 'val_regression_mae','val_regression_rmse',
              '||', 'test_mae', 'test_rmse', 'test_TP', 'test_FP', 'test_FN', 'test_precision', 'test_recall', 'test_f1', 'test_regression_mae','test_regression_rmse']
    f.write("%s\n" % ' | '.join(header))


best_mae = 1000
last_model_name = f'{stats_dir}/last_model.pth'
best_model_name = f'{stats_dir}/best_model.pth'
start_epoch = 0

if args.resume:
    resume_path = args.resume_ckpt if args.resume_ckpt else last_model_name
    if not os.path.exists(resume_path):
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
    resume_ckpt = torch.load(resume_path, map_location=device)
    if "model" in resume_ckpt:
        model.load_state_dict(resume_ckpt["model"], strict=True)
    else:
        model.load_state_dict(resume_ckpt, strict=True)
    if "optimizer" in resume_ckpt:
        optimizer.load_state_dict(resume_ckpt["optimizer"])
    if "scheduler" in resume_ckpt:
        scheduler.load_state_dict(resume_ckpt["scheduler"])
    if "best_mae" in resume_ckpt:
        best_mae = float(resume_ckpt["best_mae"])
    if "epoch" in resume_ckpt:
        start_epoch = int(resume_ckpt["epoch"]) + 1
    print(f"Resumed from {resume_path}: start_epoch={start_epoch}, best_mae={best_mae}")

model.transformer.density_warmup = args.density_warmup

localization_weight = args.localization_weight
localization_regression = args.regression_weight
unfrozen = False

if args.un_epochs >= 0 and start_epoch >= args.un_epochs:
    for param in model.backbone.parameters():
        param.requires_grad = True
    for param in model.bert.parameters():
        param.requires_grad = True
    unfrozen = True
    print(f"Resume start epoch {start_epoch} already >= unfreeze epoch {args.un_epochs}: backbone/bert are trainable.")

for epoch in range(start_epoch, args.epochs):
    if (not unfrozen) and args.un_epochs >= 0 and epoch >= args.un_epochs:
        for param in model.backbone.parameters():
            param.requires_grad = True
        for param in model.bert.parameters():
            param.requires_grad = True
        unfrozen = True
        print(
            f"Epoch {epoch}: unfreezing backbone and bert. "
            f"LRs -> head={args.lr:.2e}, backbone={args.lr * args.backbone_lr_mult:.2e}, bert={args.lr * args.bert_lr_mult:.2e}"
        )
        
    train_mae, train_rmse, train_TP, train_FP, train_FN, train_precision, train_recall, train_f1, train_mae_regression, train_rmse_regression = train(
        model, loaders, optimizer, scheduler, args, epoch_idx=epoch, total_epochs=args.epochs
    )
    val_mae, val_rmse, val_TP, val_FP, val_FN, val_precision, val_recall, val_f1, val_mae_regression, val_rmse_regression = eval_fn('val', model, loaders, args)
    
    if best_mae > val_mae:
        best_mae = val_mae
        print(f"New best mae: {best_mae}")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "best_mae": best_mae,
            },
            best_model_name,
        )
    # Keep a single rolling checkpoint: overwrite last_model.pth every epoch.
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_mae": best_mae,
        },
        last_model_name,
    )

    stats.append([train_mae, train_rmse, train_TP, train_FP, train_FN, train_precision, train_recall, train_f1,train_mae_regression, train_rmse_regression,
                   "||", val_mae, val_rmse, val_TP, val_FP, val_FN, val_precision, val_recall, val_f1,val_mae_regression, val_rmse_regression,
                     "||", 0,0,0,0,0, 0,0,0])

    with open(stats_file, 'a') as f:
        s = stats[-1]
        for i, x in enumerate(s):
            if type(x) != str:
                s[i] = str(round(x,4))
        f.write("%s\n" % ' | '.join(s))

# Inference on test set
inference_model = best_model_name if os.path.exists(best_model_name) else last_model_name
print(f"Inference on test set using model: {inference_model}")
model = load_model(CONFIG_PATH, inference_model, mode='test')
model = model.to(device)
test_mae, test_rmse, test_TP, test_FP, test_FN, test_precision, test_recall, test_f1, test_mae_regression, test_rmse_regression = eval('test', model, loaders, args)
print(f"test MAE: {test_mae:5.2f}, RMSE: {test_rmse:5.2f}, TP: {test_TP}, FP: {test_FP}, FN: {test_FN}, precision: {test_precision:5.2f}, recall: {test_recall:5.2f}, f1: {test_f1:5.2f}, mae_regression: {test_mae_regression:5.2f}, mae_regression: {test_rmse_regression:5.2f}")
# write to stats file
line_inference = [0,0,0,0,0, 0,0,0, "||", 0,0,0,0,0, 0,0,0, "||", test_mae, test_rmse, test_TP, test_FP, test_FN, test_precision, test_recall, test_f1, test_mae_regression, test_rmse_regression]
with open(stats_file, 'a') as f:
    s = line_inference
    for i, x in enumerate(s):
        if type(x) != str:
            s[i] = str(round(x,4))
    f.write("%s\n" % ' | '.join(s))
