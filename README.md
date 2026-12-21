# Arnold Cat Map — Diffusion Patch Experiments

Reproduction code and results for the paper:

> Can Diffusion Save the Arnold Cat Map? Linear-Algebraic Attacks and a Patch

## Contents

- `eksperimen.py` — runs experiments E1–E6, writes `hasil.txt`, and renders `fig_scores.png` and `fig_histogram.png`.
- `render_fig1.py` — generates the deterministic 256 × 256 test image and `fig1_contact.png`; imported by `eksperimen.py`.
- `hasil.txt` — raw output from E1–E6.

## Requirements

- Python 3
- NumPy
- Google Chrome, Chromium, or Microsoft Edge for PNG rendering. Set `BROWSER_PATH` if the browser is not found automatically.

## Run

```bash
python -m pip install -r requirements.txt
python eksperimen.py
python render_fig1.py
```
