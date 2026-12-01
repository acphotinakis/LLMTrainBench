---
name: security-review
description: The security rules specific to this repo — checkpoint deserialization, Streamlit HTML rendering, and evaluation isolation. Use when touching src/checkpoint.py, scripts/train_transformer.py, or ui/.
---

# Security review

## Trust boundaries in this repo
- `src/checkpoint.py` and `scripts/train_transformer.py` — load `.pt` checkpoints with `torch.load(..., weights_only=False)`
- `ui/app.py`, `ui/stage_page.py`, `ui/theme.py`, `ui/pages/1_Data.py` — render HTML via `st.markdown(..., unsafe_allow_html=True)`

## Never
- Never pass untrusted or unescaped external text into `st.markdown(..., unsafe_allow_html=True)` in `ui/`
- Never load untrusted `.pt` checkpoints with `weights_only=False` in `src/checkpoint.py` or `scripts/train_transformer.py`

## Before merging a change to `src/checkpoint.py`, `scripts/train_transformer.py`, or `ui/`
- Confirm `torch.load(..., weights_only=False)` is only used for locally produced training checkpoints, or migrate to `weights_only=True` where possible
- Confirm any `unsafe_allow_html=True` block in `ui/` renders only static or escaped strings
