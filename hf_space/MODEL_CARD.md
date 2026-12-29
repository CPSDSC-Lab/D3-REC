---
license: cc-by-nc-4.0
tags:
  - referring-expression-counting
  - object-counting
  - groundingdino
  - density-estimation
  - aaai-2027
datasets:
  - rec-8k
  - fsc-147
---

# D3-REC (AAAI 2027) — Official Pretrained Checkpoints

Official PyTorch inference-only checkpoints for the AAAI 2027 paper:

> **D3-REC: Decoupled Density Guidance with Attribute Decomposition and Diffusion Prior for Referring Expression Counting**<br>
> Cheng Qian, Ying Mao, Jiwu Cao, Siqi Lin, Jinhao Zhu, Jun Sang*<br>
> *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI), 2027*

- **Code & ATTR Subset:** https://github.com/CPSDSC-Lab/D3-REC
- **GitHub Release (`v1.0.0`):** https://github.com/CPSDSC-Lab/D3-REC/releases/tag/v1.0.0

## Files & Verified Metrics

| File | Task | Size | SHA-256 (first 16 hex) | Verified Metrics |
|---|---|---:|---|---|
| `d3rec_rec8k_final.pth` | REC-8K Val (`D3-REC†`) | 785.15 MiB | `f05f536df80016fe` | MAE **4.39** / RMSE **14.31** / P **0.77** / R **0.69** / F1 **0.73** |
| `d3rec_rec8k_final.pth` | REC-8K Test (`D3-REC†`) | 785.15 MiB | `f05f536df80016fe` | MAE **4.43** / RMSE **16.29** / P **0.78** / R **0.71** / F1 **0.74** |
| `d3rec_rec8k_final.pth` | REC-8K Val / Test (`D3-REC`) | 785.15 MiB | `f05f536df80016fe` | Val **5.17 / 14.84 / F1 0.74** / Test **5.21 / 17.01 / F1 0.75** |
| `d3rec_rec8k_final.pth` | ATTR (2,734 entries / 2,343 pairs) | 785.15 MiB | `f05f536df80016fe` | MAE **4.39** / AD-MAE **5.67** / APDR **89.88%** |
| `d3rec_fsc147_final.pth` | FSC-147 Val / Test | 722.35 MiB | `ea77ba587124c2fc` | Val **10.16 / 34.78** / Test **9.26 / 77.25** |

## Quick Usage

```python
from huggingface_hub import hf_hub_download
from PIL import Image
from demo import load_d3rec_model, predict_single, render_results

ckpt = hf_hub_download(repo_id="CPSDSC-Lab/D3-REC", filename="d3rec_rec8k_final.pth")
model, device = load_d3rec_model(ckpt)
img = Image.open("parking.jpg").convert("RGB")

res_a = predict_single(model, img, "gray car", device=device)
res_b = predict_single(model, img, "black car", device=device)
render_results(res_a, res_b).save("compare.png")
```

## Citation

```bibtex
@inproceedings{qian2027d3rec,
  title     = {D3-REC: Decoupled Density Guidance with Attribute Decomposition and Diffusion Prior for Referring Expression Counting},
  author    = {Qian, Cheng and Mao, Ying and Cao, Jiwu and Lin, Siqi and Zhu, Jinhao and Sang, Jun},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## License

- **Pretrained Checkpoints & ATTR Evaluation Subset:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (Non-Commercial Research Only).
- **Source Code:** [Apache-2.0](https://github.com/CPSDSC-Lab/D3-REC/blob/main/LICENSE).
