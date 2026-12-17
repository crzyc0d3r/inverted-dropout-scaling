# Inverted dropout and activation scaling

Compare naive masking with inverted dropout in NumPy. The demo measures
how training and inference differ when a layer randomly drops activations.

## Why scale the surviving activations?

Suppose a neuron receives 100 inputs, each with activation and weight 1.
At a dropout probability of 0.4, masking alone gives an expected sum of 60
during training and a sum of 100 during inference.

Inverted dropout divides each retained activation by the probability of
keeping it. For a fixed activation $`x`$ and a Bernoulli mask $`M`$ that
equals one with probability $`1-p`$ and drop probability below one,

```math
\mathbb{E}\left[\frac{xM}{1-p}\right]=\frac{x(1-p)}{1-p}=x.
```

This preserves the **mean**. Individual training draws still vary, while
the layer returns the original activations at inference.

## Code map

| File | Purpose |
|---|---|
| `dropout.py` | `Dropout` layer with train/eval modes and an `inverted` switch (naive vs standard) |
| `demo.py` | Three experiments: the 100-neuron expectation check, an exact element-level `x/(1-p)` verification, and Monte-Carlo distributions of the pre-activation sum |
| `requirements.txt` | numpy, matplotlib |

## What runs where

![Inverted dropout and activation scaling · Architecture and data flow](docs/architecture.svg)

## Run it

```bash
pip install -r requirements.txt
python demo.py          # prints all three experiments (with asserts)
python demo.py --plot   # also saves distributions.png
```

Expected output: naive-dropout training mean ≈ 60, inverted ≈ 100,
inference = 100; the element check asserts that every retained value
equals $`\frac{x}{1-p}`$ and that eval mode is an exact identity.
