"""Three experiments that show why inverted scaling is not optional.

1. The 100-neuron thought experiment: a unit receiving 100 inputs of 1.0
   through unit weights sees ~60 during naive-dropout training (p=0.4)
   but exactly 100 at inference. Inverted dropout restores ~100.
2. Element-level check: surviving values equal x / (1 - p) exactly.
3. Monte-Carlo distributions of the pre-activation sum under naive
   training, inverted training, and inference (optional histogram).

Usage:
    python demo.py [--plot]
"""

from __future__ import annotations

import argparse

import numpy as np

from dropout import Dropout

P = 0.4
SEED = 0


def experiment_1_expected_input() -> None:
    print("=" * 68)
    print("1) A neuron fed by 100 units, all activations = 1, all weights = 1")
    print("=" * 68)
    rng = np.random.default_rng(SEED)
    x = np.ones(100)
    trials = 10_000

    naive = Dropout(P, inverted=False, rng=rng).train()
    inverted = Dropout(P, inverted=True, rng=rng).train()
    off = Dropout(P).eval()

    naive_mean = np.mean([naive(x).sum() for _ in range(trials)])
    inv_mean = np.mean([inverted(x).sum() for _ in range(trials)])
    eval_val = off(x).sum()

    print(f"  training input, naive dropout (p={P}):    {naive_mean:7.2f}")
    print(f"  training input, inverted dropout:         {inv_mean:7.2f}")
    print(f"  inference input (dropout disabled):       {eval_val:7.2f}")
    print("  -> naive training feeds downstream layers ~60 while inference")
    print("     feeds them 100; the 1/(1-p) rescale removes the mismatch.\n")


def experiment_2_element_check() -> None:
    print("=" * 68)
    print("2) Surviving elements are exactly x / (1 - p)")
    print("=" * 68)
    rng = np.random.default_rng(SEED)
    x = rng.random(8)
    layer = Dropout(P, inverted=True, rng=np.random.default_rng(1)).train()
    y = layer(x)

    print(f"  input:  {np.array2string(x, precision=2)}")
    print(f"  output: {np.array2string(y, precision=2)}")
    kept = y != 0
    assert np.allclose(y[kept], x[kept] / (1 - P)), "scaling mismatch!"
    print(f"  kept values match x / (1 - p) = x / {1 - P:.1f}  (assert passed)")

    layer.eval()
    y_eval = layer(x)
    assert np.array_equal(y_eval, x)
    print("  eval mode neither drops nor scales (assert passed)\n")


def experiment_3_distributions(plot: bool) -> None:
    print("=" * 68)
    print("3) Distribution of the pre-activation sum (10,000 samples)")
    print("=" * 68)
    rng = np.random.default_rng(SEED)
    trials = 10_000
    x = np.ones(100)

    naive = Dropout(P, inverted=False, rng=rng).train()
    inverted = Dropout(P, inverted=True, rng=rng).train()

    naive_sums = np.array([naive(x).sum() for _ in range(trials)])
    inv_sums = np.array([inverted(x).sum() for _ in range(trials)])

    print(f"  naive train:    mean={naive_sums.mean():6.2f}  std={naive_sums.std():5.2f}")
    print(f"  inverted train: mean={inv_sums.mean():6.2f}  std={inv_sums.std():5.2f}")
    print(f"  inference:      mean={x.sum():6.2f}  std= 0.00")
    print("  -> inverted dropout centers training statistics on the")
    print("     inference value; naive dropout is biased low by (1-p).")

    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(naive_sums, bins=40, alpha=0.6, label="naive train (biased)")
        ax.hist(inv_sums, bins=40, alpha=0.6, label="inverted train")
        ax.axvline(100, color="k", linestyle="--", label="inference value")
        ax.set_xlabel("pre-activation sum")
        ax.set_ylabel("count")
        ax.set_title(f"Dropout p={P}: training vs inference input scale")
        ax.legend()
        fig.tight_layout()
        fig.savefig("distributions.png", dpi=150)
        print("  saved histogram to distributions.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true",
                        help="save histogram to distributions.png")
    args = parser.parse_args()

    experiment_1_expected_input()
    experiment_2_element_check()
    experiment_3_distributions(args.plot)
