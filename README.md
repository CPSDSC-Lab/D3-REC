# D3-REC (AAAI 2027)

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-blue.svg)](https://aaai.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CPSDSC-Lab/D3-REC/blob/main/notebooks/D3_REC_Colab_Demo.ipynb)
[![Weights v1.0.0](https://img.shields.io/badge/Weights-Release%20v1.0.0-green.svg)](https://github.com/CPSDSC-Lab/D3-REC/releases/tag/v1.0.0)
[![ATTR Subset](https://img.shields.io/badge/Dataset-ATTR%20(2%2C343%20Pairs)-orange.svg)](data/attr/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Code License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache--2.0-blue.svg)](LICENSE)
[![Weights & ATTR: CC BY-NC 4.0](https://img.shields.io/badge/Weights%20%26%20ATTR-CC%20BY--NC%204.0-lightgrey.svg)](LICENSE_WEIGHTS_AND_DATA)

Official PyTorch implementation, deterministic **ATTR** evaluation metadata, interactive demos, and reproducible checkpoints for the AAAI 2027 paper:

> **D3-REC: Decoupled Density Guidance with Attribute Decomposition and Diffusion Prior for Referring Expression Counting**  
> Cheng Qian, Ying Mao, Jiwu Cao, Siqi Lin, Jinhao Zhu, Jun Sang\*  
> *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI), 2027*

---

## Overview

**Referring Expression Counting (REC)** estimates the number and locations of objects described by a fine-grained natural-language query (e.g., *"gray car"* vs. *"black car"*). Existing Contextual Attribute Density (CAD) frameworks rely on a single `[CLS]`-derived density map to guide both object-center localization and attribute filtering, causing semantic interference between **WHERE** objects are and **WHICH** attributes they satisfy.

**D3-REC** resolves this within a unified end-to-end architecture through three coordinated components:

- **DDG (Decoupled Density Guidance):** Splits density estimation into a **class-density path** ($D^{\text{cls}}$, object-center localization / WHERE) and an **attribute-density path** ($D^{\text{attr}}$, attribute-conditioned cues / WHICH), injecting them via spatial attention and second-stage channel gating respectively.
- **ADM (Attribute Decomposition Module):** Softly classifies each text token into *category*, *attribute*, and *context* roles, producing a weighted category vector for SCGM and attribute-weighted token embeddings for AttrSCGM.
- **SDPR (Stable Diffusion Prior Refinement):** Uses cross-attention maps extracted from a frozen Stable Diffusion v1.5 UNet on real images to regularize $D^{\text{cls}}$ via gated fusion and spatial KL alignment during training only, introducing **zero inference-time overhead**.

---

## Pretrained Weights & Reproducible Metrics

Download the inference-only checkpoints from [GitHub Releases](https://github.com/CPSDSC-Lab/D3-REC/releases) and place them under `./weights/`:

```text
weights/
├── d3rec_rec8k_final.pth     # 785.15 MB (REC-8K & ATTR full model)
└── d3rec_fsc147_final.pth    # 722.35 MB (FSC-147 transfer model)
```

| Checkpoint | Task | Size | SHA-256 (first 16 hex) | Verified Metrics |
|---|---|---:|---|---|
| `d3rec_rec8k_final.pth` | REC-8K Val (`D3-REC†`) | 785.15 MB | `f05f536df80016fe` | MAE **4.39** / RMSE **14.31** / P **0.77** / R **0.69** / F1 **0.73** |
| `d3rec_rec8k_final.pth` | REC-8K Test (`D3-REC†`) | 785.15 MB | `f05f536df80016fe` | MAE **4.43** / RMSE **16.29** / P **0.78** / R **0.71** / F1 **0.74** |
| `d3rec_rec8k_final.pth` | REC-8K Val (`D3-REC`) | 785.15 MB | `f05f536df80016fe` | MAE **5.17** / RMSE **14.84** / P **0.73** / R **0.74** / F1 **0.74** |
| `d3rec_rec8k_final.pth` | REC-8K Test (`D3-REC`) | 785.15 MB | `f05f536df80016fe` | MAE **5.21** / RMSE **17.01** / P **0.75** / R **0.75** / F1 **0.75** |
| `d3rec_rec8k_final.pth` | ATTR (2,734 entries / 2,343 pairs) | 785.15 MB | `f05f536df80016fe` | MAE **4.39** / AD-MAE **5.67** / APDR **89.88%** (Easy 96.08% / Med 87.96% / Hard 77.97%) |
| `d3rec_fsc147_final.pth` | FSC-147 Val | 722.35 MB | `ea77ba587124c2fc` | MAE **10.16** / RMSE **34.78** |
| `d3rec_fsc147_final.pth` | FSC-147 Test | 722.35 MB | `ea77ba587124c2fc` | MAE **9.26** / RMSE **77.25** |

Full SHA-256 checksums:
```text
f05f536df80016fef35b2387e0718535cc378e0c75edfe9e3b93a912ef5fe3c2  d3rec_rec8k_final.pth
ea77ba587124c2fcbf8008e93cbdb958e7a273642f9864ef007f55216ea652df  d3rec_fsc147_final.pth
```

---

## Interactive Demo (CLI / Colab / Hugging Face Spaces)

- **Google Colab (T4 GPU):** Click [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CPSDSC-Lab/D3-REC/blob/main/notebooks/D3_REC_Colab_Demo.ipynb) to run single-query counting or same-image paired attribute contrast directly in the browser.
- **CLI (single image or paired attribute contrast):**
  ```bash
  python demo.py \
    --image path/to/parking.jpg \
    --prompt "gray car" \
    --prompt_b "black car" \
    --checkpoint ./weights/d3rec_rec8k_final.pth \
    --out d3rec_compare.png
  ```
- **Gradio Web UI / Hugging Face Spaces:**
  ```bash
  pip install gradio huggingface_hub
  python app.py
  ```
  Deployment templates for **Hugging Face Spaces** (ZeroGPU & CPU compatible) and **Hugging Face Model Hub** are provided under [`hf_space/`](hf_space/).

---

## Installation

Reported experiments use Ubuntu 22.04, Python 3.12, PyTorch 2.8.0, CUDA 12.8, and a single NVIDIA GeForce RTX 5090 (32 GB).

1. Install PyTorch (matching your CUDA version) and [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. *(Optional, for offline environments)* Set `BERT_MODEL_PATH` to a local `bert-base-uncased` directory; otherwise `transformers` loads `bert-base-uncased` from Hugging Face automatically:
   ```bash
   export BERT_MODEL_PATH=/path/to/bert-base-uncased
   ```

---

## Data Preparation

Download the official datasets from their original repositories:

- **REC-8K:** [sydai/referring-expression-counting](https://github.com/sydai/referring-expression-counting)  
  Generated REC-8K density maps can be downloaded from [Baidu Netdisk (pwd: `8wa3`)](https://pan.baidu.com/s/10PjtyFNUpBuDdBun1SEINw?pwd=8wa3).
- **FSC-147:** [cvlab-stonybrook/LearningToCountEverything](https://github.com/cvlab-stonybrook/LearningToCountEverything) (uses the official adaptive density maps directly).

Place the datasets under `./datasets/` (or set `REC8K_ROOT` / `REC8K_DENSITY_DIR` / `FSC147_ROOT`):

```text
datasets/
├── rec-8k/
│   ├── annotations.json
│   ├── splits.json
│   ├── density_maps/
│   └── <REC-8K images>
└── fsc147/
    ├── annotation_FSC147_384.json
    ├── Train_Test_Val_FSC_147.json
    ├── images_384_VarV2/
    └── gt_density_map_adaptive_384_VarV2/
```

### Deterministic ATTR Evaluation Subset

The deterministic **ATTR** subset derived from the REC-8K test split (1,170 groups, 2,734 entries, 2,343 same-image contrastive pairs across 6 attribute types) is included directly in [`data/attr/`](data/attr/):

- `data/attr/attr_subset_entries.csv`
- `data/attr/attr_subset_pairs.csv`
- `data/attr/attr_subset_stats.json`

| Type | Groups | Entries | Pairs |
|---|---:|---:|---:|
| Action | 299 | 601 | 305 |
| Age | 191 | 438 | 303 |
| Color | 122 | 553 | 1,125 |
| Gender | 201 | 402 | 201 |
| Location | 81 | 188 | 133 |
| Orientation | 276 | 552 | 276 |
| **Total** | **1,170** | **2,734** | **2,343** |

You can also regenerate it deterministically from REC-8K:
```bash
python build_attr_subset.py \
  --anno_path ./datasets/rec-8k/annotations.json \
  --splits_path ./datasets/rec-8k/splits.json \
  --split test --output_dir ./data/attr
```

---

## Evaluation & Exact Reproduction

All entry points fix seed `314` across Python, NumPy, and PyTorch with deterministic cuDNN settings.

### 1. REC-8K Evaluation (`D3-REC†` and `D3-REC`)

Reproduce **Table 1 & Table 4** (`D3-REC†`, Test: `MAE 4.43 / RMSE 16.29 / P 0.78 / R 0.71 / F1 0.74`, Val: `MAE 4.39 / RMSE 14.31 / P 0.77 / R 0.69 / F1 0.73`):
```bash
# REC-8K Test (D3-REC†)
python test_rec.py \
  --pretrain_model ./weights/d3rec_rec8k_final.pth \
  --data_root ./datasets/rec-8k \
  --eval_split test \
  --eval_impl eval_fn_dagger_calibrated \
  --dagger_calib_a 1.10 --dagger_calib_b 0.0 \
  --use_ddg --use_adm --use_sdpr \
  --stats_dir ./outputs/rec8k_test_dagger

# REC-8K Val (D3-REC†)
python test_rec.py \
  --pretrain_model ./weights/d3rec_rec8k_final.pth \
  --data_root ./datasets/rec-8k \
  --eval_split val \
  --eval_impl eval_fn_dagger_calibrated \
  --dagger_calib_a 1.10 --dagger_calib_b 0.0 \
  --use_ddg --use_adm --use_sdpr \
  --stats_dir ./outputs/rec8k_val_dagger
```

Direct decoder evaluation (`D3-REC`, Val: `MAE 5.17 / RMSE 14.84 / F1 0.74`, Test: `MAE 5.21 / RMSE 17.01 / F1 0.75`):
```bash
# REC-8K Val (D3-REC)
python test_rec.py \
  --pretrain_model ./weights/d3rec_rec8k_final.pth \
  --data_root ./datasets/rec-8k \
  --eval_split val \
  --eval_impl eval_fn \
  --use_ddg --use_adm --use_sdpr \
  --stats_dir ./outputs/rec8k_val_direct

# REC-8K Test (D3-REC)
python test_rec.py \
  --pretrain_model ./weights/d3rec_rec8k_final.pth \
  --data_root ./datasets/rec-8k \
  --eval_split test \
  --eval_impl eval_fn \
  --use_ddg --use_adm --use_sdpr \
  --stats_dir ./outputs/rec8k_test_direct
```

### 2. ATTR Evaluation (Tables 4, 5, and 6)

Reproduce **MAE 4.39 / AD-MAE 5.67 / APDR 89.88%** and difficulty-level breakdowns (`Easy 8.22 / 96.08%`, `Medium 3.64 / 87.96%`, `Hard 2.24 / 77.97%`):
```bash
python eval_attr_subset.py \
  --checkpoint ./weights/d3rec_rec8k_final.pth \
  --entries_csv ./data/attr/attr_subset_entries.csv \
  --pairs_csv ./data/attr/attr_subset_pairs.csv \
  --anno_path ./datasets/rec-8k/annotations.json \
  --splits_path ./datasets/rec-8k/splits.json \
  --data_path ./datasets/rec-8k \
  --output_dir ./outputs/attr_eval \
  --use_ddg --use_adm --use_sdpr

python report_attr_metrics.py --results_dir ./outputs/attr_eval
```

### 3. FSC-147 Transfer Evaluation (Table 2)

Reproduce **Val: `MAE 10.16 / RMSE 34.78`** and **Test: `MAE 9.26 / RMSE 77.25`** (standalone, does not require REC-8K):
```bash
# FSC-147 Val
python test_fsc.py \
  --config ./GroundingDINO/groundingdino/config/GroundingDINO_SwinT_density_guide.py \
  --pretrain_model ./weights/d3rec_fsc147_final.pth \
  --load_mode val \
  --eval_impl eval_reproduce \
  --stats_dir ./outputs/fsc147_val

# FSC-147 Test
python test_fsc.py \
  --config ./GroundingDINO/groundingdino/config/GroundingDINO_SwinT_density_guide.py \
  --pretrain_model ./weights/d3rec_fsc147_final.pth \
  --load_mode test \
  --eval_impl eval_reproduce \
  --stats_dir ./outputs/fsc147_test
```

---

## Training from Scratch

1. **Precompute training-only Stable Diffusion v1.5 cross-attention priors:**
   ```bash
   python precompute_sd_attention.py \
     --sd_model runwayml/stable-diffusion-v1-5 \
     --data_root ./datasets/rec-8k \
     --anno_file ./datasets/rec-8k/annotations.json \
     --output_dir ./datasets/rec-8k-sd-attn \
     --timestep 50 --resolution 64
   ```

2. **Train D3-REC on REC-8K:**  
   Download the official GroundingDINO Swin-T checkpoint (`groundingdino_swint_ogc.pth`) to `./weights/groundingdino_swint_ogc.pth`, then run:
   ```bash
   python train_rec8k.py \
     --pretrain_model ./weights/groundingdino_swint_ogc.pth \
     --data_root ./datasets/rec-8k \
     --epochs 20 --batch 1 --seed 314 --lr 1e-4 --weight_decay 1e-4 \
     --regression_weight 2.0 \
     --use_ddg --use_adm --use_sdpr --num_attr_slots 4 \
     --lambda_attr 0.3 --lambda_adm 0.05 --lambda_sd_kl 0.1 \
     --lambda_count_consistency 0.5 \
     --sd_attn_dir ./datasets/rec-8k-sd-attn \
     --stats_dir ./outputs/rec8k_train
   ```

3. **Fine-tune on FSC-147:**
   ```bash
   python train_fsc.py \
     --pretrain_model ./weights/d3rec_rec8k_final.pth \
     --epochs 20 --batch 4 --seed 314 --lr 2e-5 --weight_decay 1e-4 \
     --regression_weight 1.2 --un_epochs -1 \
     --stats_dir ./outputs/fsc147_train
   ```

---

## Core Modules

Key model implementations live under `GroundingDINO/groundingdino/models/GroundingDINO/`:

| Module | File | Description |
|---|---|---|
| ADM | `attribute_decomposition_module.py` | Soft token-role decomposition (category / attribute / context) |
| DDG | `context_density_module.py` | Decoupled class-similarity (`SCGM`) and attribute-similarity (`AttrSCGM`) modules |
| SDPR | `diffusion_density_refinement.py` | Training-only Stable Diffusion cross-attention prior refinement with gated fusion |
| Dual-Head Regressor | `counter.py` | Shared density backbone with class-density ($D^{\text{cls}}$) and attribute-density ($D^{\text{attr}}$) heads |
| Dual Enhancement | `coutning_attention.py` | Spatial attention from class density and second-stage channel gating with attribute density |
| Query Enhancement | `query_enhanced_module.py` | Dual-path linguistic query enhancement |
| Main Model | `groundingdino_counting_guide.py` | Full D3-REC model integrating ADM and DDG |
| Transformer Core | `transformer_counting_guide.py` | Transformer decoder with DDG / ADM / SDPR integration |

Evaluation and training utilities live under `utils/`:
- `utils/trainer_rec.py` — REC-8K training and evaluation (`eval_fn`, `eval_fn_dagger`, `eval_fn_dagger_calibrated`)
- `utils/tester_fsc.py` — FSC-147 evaluation (`eval_reproduce`, dense grid splitting & center deduplication)
- `utils/criterion.py` — Total objective ($\mathcal{L}_{\text{loc}}$, $\mathcal{L}_{\text{reg}}$, $\mathcal{L}_{\text{attr}}$, $\mathcal{L}_{\text{adm}}$, $\mathcal{L}_{\text{kl}}$, $\mathcal{L}_{\text{cc}}$)
- `utils/attr_metrics.py` — ATTR subset metrics (`AD-MAE`, `APDR`, `ACR`)

---

## Citation

If you find this work helpful, please cite our AAAI 2027 paper:

```bibtex
@inproceedings{qian2027d3rec,
  title     = {D3-REC: Decoupled Density Guidance with Attribute Decomposition and Diffusion Prior for Referring Expression Counting},
  author    = {Qian, Cheng and Mao, Ying and Cao, Jiwu and Lin, Siqi and Zhu, Jinhao and Sang, Jun},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## License

- **Source Code:** Licensed under the [Apache License, Version 2.0](LICENSE).
- **Pretrained Weights & ATTR Subset (`data/attr/`):** Licensed under [CC BY-NC 4.0](LICENSE_WEIGHTS_AND_DATA) (**non-commercial research use only**). For commercial licensing inquiries, please contact the corresponding author (`jsang@cqu.edu.cn`).
- **Third-Party Notices:** Portions of the codebase build upon [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) (Apache-2.0) and [sydai/referring-expression-counting](https://github.com/sydai/referring-expression-counting) (MIT, Copyright (c) 2024 sydai). Third-party datasets (REC-8K, FSC-147) and backbones (GroundingDINO, Stable Diffusion v1.5) remain subject to their respective licenses.
