"""N1.1 promotion rule: the prereg rule as a truth table on hand-made numbers, and a seeded paired bootstrap."""
from pathlib import Path

import pytest

from t2s import promote

ROOT = Path(__file__).resolve().parents[1]
# The owner's promotion rule as committed in docs/prereg.md (D-2). The constants below must say the same.
PREREG_RULE = ["gain over the base is at least 5 points",
               "95% paired bootstrap confidence interval of the gain excludes zero",
               "drops no more than 2 points below the base"]

TRUTH_TABLE = [
    # gain, ci_low, ci_high, valid_drop (points), promote?, failed checks
    (5.0, 0.5, 9.5, 2.0, True, set()),  # every boundary met exactly
    (8.0, 2.0, 14.0, 0.0, True, set()),
    (8.0, 2.0, 14.0, -3.0, True, set()),  # valid-SQL rate went up
    (4.99, 0.5, 9.5, 0.0, False, {"gain"}),
    (8.0, 0.0, 14.0, 0.0, False, {"ci"}),  # CI touches zero: does not exclude it
    (8.0, -1.0, 14.0, 0.0, False, {"ci"}),  # CI spans zero
    (8.0, 2.0, 14.0, 2.01, False, {"valid"}),
    (-6.0, -9.0, -3.0, 0.0, False, {"gain"}),  # CI excludes zero on the wrong side
    (4.0, -1.0, 9.0, 3.0, False, {"gain", "ci", "valid"}),
]


def test_promotion_rule_matches_the_prereg_truth_table():
    prereg = (ROOT / "docs" / "prereg.md").read_text()
    for wording in PREREG_RULE:
        assert wording in prereg, f"prereg no longer says {wording!r}; the rule below must be re-checked"
    assert (promote.MIN_GAIN, promote.CI_LEVEL, promote.MAX_VALID_DROP) == (5.0, 0.95, 2.0)
    for gain, lo, hi, drop, expected, failed in TRUTH_TABLE:
        d = promote.decide(gain=gain, ci_low=lo, ci_high=hi, valid_drop=drop)
        assert d.promote is expected, (gain, lo, hi, drop)
        assert set(d.failed) == failed, (gain, lo, hi, drop, d.failed)


def test_bootstrap_ci_is_seeded_and_paired():
    base = [0] * 50 + [1] * 50
    adapter = [1] * 10 + [0] * 40 + [1] * 50  # 10 more correct: gain 10 points
    a = promote.paired_bootstrap_ci(base, adapter, seed=7, n_boot=2000)
    assert a == promote.paired_bootstrap_ci(base, adapter, seed=7, n_boot=2000), "same seed, same CI"
    assert a != promote.paired_bootstrap_ci(base, adapter, seed=8, n_boot=2000), "the seed is used"
    assert 0 < a[0] < 10 < a[1]
    # Paired: identical per-example results give a zero-width CI. An unpaired bootstrap would not.
    assert promote.paired_bootstrap_ci(base, base, seed=7, n_boot=2000) == (0.0, 0.0)
    with pytest.raises(ValueError):
        promote.paired_bootstrap_ci(base, adapter[:-1], seed=7)


def test_evaluate_promotion_blocks_bad_adapters_and_passes_a_good_one():
    n = 100
    base = [1] * 40 + [0] * 60
    valid = [1] * n
    good = [1] * 60 + [0] * 40  # +20 points
    r = promote.evaluate_promotion(base, good, valid, valid, seed=0, n_boot=2000)
    assert r.promote and r.gain == 20.0 and r.valid_drop == 0.0 and r.ci_low > 0
    bad = [1] * 20 + [0] * 80  # a deliberately worse adapter
    assert not promote.evaluate_promotion(base, bad, valid, valid, seed=0, n_boot=2000).promote
    broken_valid = [1] * 95 + [0] * 5  # +20 points but 5 points fewer valid outputs
    r = promote.evaluate_promotion(base, good, valid, broken_valid, seed=0, n_boot=2000)
    assert not r.promote and r.failed == ["valid"] and r.valid_drop == 5.0
    small = [1] * 43 + [0] * 57  # +3 points
    assert promote.evaluate_promotion(base, small, valid, valid, seed=0, n_boot=2000).failed[0] == "gain"
    with pytest.raises(ValueError):
        promote.evaluate_promotion(base, good[:-1], valid, valid, seed=0)
