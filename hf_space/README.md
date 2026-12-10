---
title: D3-REC (AAAI 2027)
emoji: 🔍
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: "4.44.0"
python_version: "3.11"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Decoupled Density Guidance for Referring Expression Counting
---

# D3-REC: Referring Expression Counting Demo (AAAI 2027)

Interactive demo for **D3-REC: Decoupled Density Guidance with Attribute Decomposition and Diffusion Prior for Referring Expression Counting** (AAAI 2027).

## Deployment Notes (Hugging Face Spaces)

1. Create a new Space on Hugging Face (`SDK: Gradio`, `Hardware: ZeroGPU` recommended or `CPU basic`).
2. Push this repository (`app.py`, `demo.py`, `GroundingDINO/`, `utils/`) along with this `README.md` (placed at the Space root) and `hf_space/requirements.txt` (renamed to `requirements.txt` at the Space root).
3. *(Optional, recommended for faster downloads)* Upload `d3rec_rec8k_final.pth` to a Hugging Face Model repo (e.g., `CPSDSC-Lab/D3-REC`) and set the Space environment variable:
   - `D3REC_HF_REPO=CPSDSC-Lab/D3-REC`
   - Otherwise, the Space automatically downloads `d3rec_rec8k_final.pth` from GitHub Release `v1.0.0`.

## License

- **Demo & Source Code:** Apache-2.0
- **Pretrained Weights & ATTR Subset:** CC BY-NC 4.0 (Non-Commercial Research Only)
