"""The pre-registered promotion rule (docs/prereg.md, D-2).

An adapter becomes default only if its gain over the base is at least 5 points, the 95% paired bootstrap
confidence interval of the gain excludes zero, and the share of outputs that parse as valid SQLite drops no
more than 2 points below the base. All quantities are in points on a 0-100 scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MIN_GAIN = 5.0  # points
CI_LEVEL = 0.95
MAX_VALID_DROP = 2.0  # points
N_BOOT = 10_000
_EPS = 1e-9  # float noise at the boundaries (5.0 computed as 4.9999999999) must not flip a decision


@dataclass
class Decision:
    promote: bool
    failed: list[str]  # which checks failed: "gain", "ci", "valid"
    gain: float = 0.0
    ci_low: float = 0.0
    ci_high: float = 0.0
    valid_drop: float = 0.0
    detail: dict = field(default_factory=dict)


def decide(gain: float, ci_low: float, ci_high: float, valid_drop: float) -> Decision:
    """The rule on numbers. valid_drop = base valid-SQL rate minus adapter valid-SQL rate, in points."""
    failed = []
    if gain < MIN_GAIN - _EPS:
        failed.append("gain")
    if not (ci_low > 0 or ci_high < 0):  # the interval must exclude zero; touching it does not
        failed.append("ci")
    if valid_drop > MAX_VALID_DROP + _EPS:
        failed.append("valid")
    return Decision(promote=not failed, failed=failed, gain=gain, ci_low=ci_low, ci_high=ci_high,
                    valid_drop=valid_drop)


def _pair(base: list[int], adapter: list[int]) -> tuple[np.ndarray, np.ndarray]:
    if len(base) != len(adapter):
        raise ValueError(f"paired results need equal lengths, got {len(base)} and {len(adapter)}")
    if not base:
        raise ValueError("no results")
    return np.asarray(base, dtype=float), np.asarray(adapter, dtype=float)


def paired_bootstrap_ci(base: list[int], adapter: list[int], seed: int, n_boot: int = N_BOOT,
                        level: float = CI_LEVEL) -> tuple[float, float]:
    """Percentile CI of the gain (points). Each resample draws the same example indices for both models."""
    b, a = _pair(base, adapter)
    diff = 100.0 * (a - b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return float(round(lo, 9)), float(round(hi, 9))


def evaluate_promotion(base_correct: list[int], adapter_correct: list[int], base_valid: list[int],
                       adapter_valid: list[int], seed: int, n_boot: int = N_BOOT) -> Decision:
    b, a = _pair(base_correct, adapter_correct)
    bv, av = _pair(base_valid, adapter_valid)
    if len(bv) != len(b):
        raise ValueError("valid flags must cover the same examples as the correctness flags")
    gain = round(100.0 * (a.mean() - b.mean()), 9)
    valid_drop = round(100.0 * (bv.mean() - av.mean()), 9)
    lo, hi = paired_bootstrap_ci(base_correct, adapter_correct, seed=seed, n_boot=n_boot)
    d = decide(gain=gain, ci_low=lo, ci_high=hi, valid_drop=valid_drop)
    d.detail = {"n": len(b), "seed": seed, "n_boot": n_boot, "ci_level": CI_LEVEL,
                "base_exec_acc": 100.0 * b.mean(), "adapter_exec_acc": 100.0 * a.mean(),
                "base_valid_sql_rate": 100.0 * bv.mean(), "adapter_valid_sql_rate": 100.0 * av.mean()}
    return d


def bootstrap_ci(flags: list[int], seed: int, n_boot: int = N_BOOT, level: float = CI_LEVEL) -> tuple[float, float]:
    """Percentile CI (points) of one model's rate, for the quality rows. Not part of the promotion rule."""
    if not flags:
        raise ValueError("no results")
    x = 100.0 * np.asarray(flags, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return float(round(lo, 9)), float(round(hi, 9))
