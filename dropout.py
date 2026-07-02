"""Dropout from scratch, with and without the inverted-scaling step.

Everyone knows dropout zeroes activations at random during training.
The detail that is easy to miss: the surviving activations must also be
scaled by 1/(1-p) during training ("inverted dropout"), otherwise the
downstream layers see systematically smaller inputs at training time
than at inference time.

``Dropout(p, inverted=True)`` is what every modern framework implements.
``Dropout(p, inverted=False)`` is the naive version, kept here so the
scale mismatch can be measured directly.
"""

from __future__ import annotations

import numpy as np


class Dropout:
    def __init__(self, p: float, inverted: bool = True,
                 rng: np.random.Generator | None = None):
        if not 0.0 <= p < 1.0:
            raise ValueError("dropout rate must be in [0, 1)")
        self.p = p
        self.inverted = inverted
        self.rng = rng or np.random.default_rng()
        self.training = True

    def train(self) -> "Dropout":
        self.training = True
        return self

    def eval(self) -> "Dropout":
        self.training = False
        return self

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if not self.training or self.p == 0.0:
            # Inference: no units dropped, no scaling.
            return x
        mask = self.rng.random(x.shape) >= self.p
        out = x * mask
        if self.inverted:
            out = out / (1.0 - self.p)
        return out
