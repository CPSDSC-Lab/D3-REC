"""Common helpers for benchmark entry points."""

import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def save_metrics(directory, filename, split, implementation, metrics):
    names = [
        "mae",
        "rmse",
        "TP",
        "FP",
        "FN",
        "precision",
        "recall",
        "f1",
        "regression_mae",
        "regression_rmse",
    ]
    values = [float(value) for value in metrics]
    print(split, implementation, " | ".join(f"{key}={v:.4f}" for key, v in zip(names, values)))
    path = Path(directory) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        if out.tell() == 0:
            print("split", "implementation", *names, sep=" | ", file=out)
        print(split, implementation, *(round(x, 4) for x in values), sep=" | ", file=out)
