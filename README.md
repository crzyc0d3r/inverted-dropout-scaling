# inverted-dropout-scaling

A tiny numpy lab for the part of dropout most people skip: the
**1/(1-p) rescaling of surviving activations during training**
("inverted dropout"), and what breaks without it.

## Why this matters

The popular description of dropout — "randomly zero neurons during
training, do nothing at inference" — is incomplete. Consider a neuron
receiving input from 100 units whose activations and weights are all 1:

- training with p = 0.4 and *only* masking → expected input ≈ **60**
- inference (no dropout) → input = **100**

Downstream layers would train against one input scale and be evaluated
against another, so the network's calibration silently breaks between
training and inference. The fix used by every modern framework (this is
what `torch.nn.Dropout` does) is to also divide the surviving
activations by `1 - p` during training. The expectation is then
preserved:

```
E[x * mask / (1 - p)] = x * (1 - p) / (1 - p) = x
```

so training-time and inference-time statistics agree, and inference
requires no special handling at all. This repo implements both the
naive and inverted variants from scratch and measures the mismatch.

## Code map

| File | Purpose |
|---|---|
| `dropout.py` | `Dropout` layer with train/eval modes and an `inverted` switch (naive vs standard) |
| `demo.py` | Three experiments: the 100-neuron expectation check, an exact element-level `x/(1-p)` verification, and Monte-Carlo distributions of the pre-activation sum |
| `requirements.txt` | numpy, matplotlib |

## What runs where

```mermaid
flowchart LR
    D[dropout.py<br/>Dropout layer] --> E1[exp 1: expected input<br/>naive ~60 vs inverted ~100]
    D --> E2[exp 2: kept values<br/>equal x / 1-p exactly]
    D --> E3[exp 3: Monte-Carlo<br/>train vs inference distributions]
    E3 -->|--plot| H[distributions.png]
```

## Run it

```bash
pip install -r requirements.txt
python demo.py          # prints all three experiments (with asserts)
python demo.py --plot   # also saves distributions.png
```

Expected output: naive-dropout training mean ≈ 60, inverted ≈ 100,
inference = 100; the element check asserts that every retained value
equals `x / (1 - p)` and that eval mode is an exact identity.
