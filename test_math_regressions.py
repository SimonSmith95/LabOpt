"""
test_math_regressions.py
========================
Regression tests for the 12 mathematical / logical bugs identified in the
audit. Each test is named after the bug it covers so failures are immediately
actionable.

Run with:
    pytest test_math_regressions.py -v

No Qt, no GUI. All tests are pure-math or use Optuna in-memory.
"""
from __future__ import annotations

import math
import numpy as np
import pytest
import pandas as pd


# ══════════════════════════════════════════════════════════════════════════════
# BUG 1 — doe_math.py _scale_unit_to_param: multi-subrange u not rescaled
# Expected behaviour: LHS samples fill the FULL width of each sub-range.
# ══════════════════════════════════════════════════════════════════════════════

class TestBug1MultiSubrangeScaling:
    """
    With sub-ranges [0, 5] and [7, 10] and 2000 LHS samples:
      - Values in sub-range 1 must span [0, 5] fully (not just [0, ~3.1])
      - Values in sub-range 2 must span [7, 10] fully (not just [~8.9, 10])
    """

    def _generate(self, n: int = 2000):
        from doe_math import generate_doe
        from parameter_config import (
            AllowedSubRange, ObjectiveConfig, ParameterConfig,
            ParameterType, StudyConfig,
        )
        config = StudyConfig(
            parameters=[
                ParameterConfig(
                    name="x",
                    ptype=ParameterType.FLOAT,
                    full_min=0.0,
                    full_max=10.0,
                    allowed_subranges=[
                        AllowedSubRange(0.0, 5.0),
                        AllowedSubRange(7.0, 10.0),
                    ],
                )
            ],
            objectives=[ObjectiveConfig("y", "minimize")],
        )
        df, warnings = generate_doe(config, n_points=n, strategy="LHS", seed=42)
        return df["x"].values

    def test_no_values_in_dead_zone(self):
        """No generated value should fall in the dead zone (5, 7)."""
        vals = self._generate()
        in_dead = ((vals > 5.0) & (vals < 7.0))
        assert not in_dead.any(), (
            f"{in_dead.sum()} values fell in dead zone (5, 7): "
            f"{vals[in_dead][:5]}"
        )

    def test_first_subrange_covers_full_width(self):
        """
        Sub-range [0, 5]: minimum generated value must be < 0.5 AND
        maximum must be > 4.5 — the entire width must be covered.
        """
        vals = self._generate()
        sr1 = vals[vals <= 5.0]
        assert len(sr1) > 0, "No values in sub-range [0, 5]"
        assert sr1.min() < 0.5, (
            f"Sub-range [0,5] minimum is {sr1.min():.4f} — lower end never sampled. "
            "Bug: u not rescaled within sub-range allocation."
        )
        assert sr1.max() > 4.5, (
            f"Sub-range [0,5] maximum is {sr1.max():.4f} — upper end never sampled. "
            "Bug: u not rescaled within sub-range allocation."
        )

    def test_second_subrange_covers_full_width(self):
        """
        Sub-range [7, 10]: minimum generated value must be < 7.5 AND
        maximum must be > 9.5.
        """
        vals = self._generate()
        sr2 = vals[vals >= 7.0]
        assert len(sr2) > 0, "No values in sub-range [7, 10]"
        assert sr2.min() < 7.5, (
            f"Sub-range [7,10] minimum is {sr2.min():.4f} — lower end never sampled. "
            "Bug: u not rescaled within sub-range allocation."
        )
        assert sr2.max() > 9.5, (
            f"Sub-range [7,10] maximum is {sr2.max():.4f} — upper end never sampled. "
            "Bug: u not rescaled within sub-range allocation."
        )

    def test_proportional_split_between_subranges(self):
        """
        Sub-range widths: 5 and 3 → expected split ≈ 62.5% / 37.5%.
        Allow ±10 percentage points for sampling variance.
        """
        vals = self._generate(n=5000)
        in_sr1 = (vals <= 5.0).sum()
        in_sr2 = (vals >= 7.0).sum()
        total = in_sr1 + in_sr2
        assert total > 0
        pct_sr1 = in_sr1 / total
        assert 0.52 < pct_sr1 < 0.73, (
            f"Sub-range 1 got {pct_sr1*100:.1f}% of samples (expected ~62.5%). "
            "Proportional allocation is broken."
        )


# ══════════════════════════════════════════════════════════════════════════════
# BUG 2 — surrogate_quality.py: RMSE computed on training data
# Expected: returned rmse reflects generalisation error, not training error.
# ══════════════════════════════════════════════════════════════════════════════

class TestBug2TrainingRMSE:
    """
    For a deliberately noisy function (sigma_noise = 2 on a [0,1]-range signal),
    a Random Forest trained on 30 points will have training RMSE ≈ 0 but
    CV RMSE should be > 0.3. The bug returns near-zero; the fix returns a real
    estimate.
    """

    def _make_study(self, tmp_path):
        from parameter_config import (
            ObjectiveConfig, ParameterConfig, ParameterType, StudyConfig,
        )
        from optuna_builder import build_study, load_historical_trials
        cfg = StudyConfig(
            parameters=[
                ParameterConfig("x", ParameterType.FLOAT,
                                full_min=0.0, full_max=1.0)
            ],
            objectives=[ObjectiveConfig("y", "minimize")],
            sampler_name="Random",
        )
        study = build_study(cfg, str(tmp_path / "rmse.db"), "rmse_study")
        rng = np.random.default_rng(99)
        # Signal range ≈ 1, noise std = 2  → SNR < 1 → RF can't fit well
        x_vals = rng.uniform(0, 1, 30)
        trials = [
            {"params": {"x": float(x)},
             "values": [float(np.sin(x * np.pi) + rng.normal(0, 2.0))]}
            for x in x_vals
        ]
        load_historical_trials(study, trials, cfg)
        return study, cfg

    def test_rmse_is_not_near_zero(self, tmp_path):
        """
        A noisy fit must have rmse > 0.3. Training RMSE would be ≈ 0 (RF
        memorises training data). CV RMSE reflects real generalisation error.
        """
        from surrogate_quality import compute_surrogate_quality
        study, cfg = self._make_study(tmp_path)
        result = compute_surrogate_quality(study, cfg)
        assert result["rmse"] is not None, "rmse must not be None"
        assert result["rmse"] > 0.3, (
            f"rmse = {result['rmse']:.6f} — suspiciously close to zero. "
            "This indicates RMSE is computed on training data (RF in-bag fit), "
            "not on held-out data. Fix: use cross_val_score with neg_mean_squared_error."
        )


# ══════════════════════════════════════════════════════════════════════════════
# BUG 3 — power_analysis_math.py: Cohen's d labels shifted by one tier
# Expected: d=0.5 → "Medium", d=0.8 → "Large" per Cohen (1988).
# ══════════════════════════════════════════════════════════════════════════════

class TestBug3CohensLabels:
    """
    Cohen (1988) canonical thresholds:
      d < 0.2  → "Negligible" (or "Small" in some conventions)
      d ≥ 0.2  → "Small"
      d ≥ 0.5  → "Medium"
      d ≥ 0.8  → "Large"
    """

    def test_d_0_5_is_medium(self):
        from power_analysis_math import compute_required_n
        result = compute_required_n(sigma=10.0, delta=5.0)  # d = 0.5
        assert result["effect_tag"] == "Medium", (
            f"d=0.5 should be 'Medium' per Cohen (1988), got {result['effect_tag']!r}. "
            "The code shifts labels one tier up: 'Medium' → 'Large', etc."
        )

    def test_d_0_8_is_large(self):
        from power_analysis_math import compute_required_n
        result = compute_required_n(sigma=10.0, delta=8.0)  # d = 0.8
        assert result["effect_tag"] == "Large", (
            f"d=0.8 should be 'Large' per Cohen (1988), got {result['effect_tag']!r}. "
            "The code labels this as 'Very large'."
        )

    def test_d_0_3_is_small(self):
        from power_analysis_math import compute_required_n
        result = compute_required_n(sigma=10.0, delta=3.0)  # d = 0.3
        assert result["effect_tag"] == "Small", (
            f"d=0.3 should be 'Small' per Cohen (1988), got {result['effect_tag']!r}."
        )

    def test_d_0_1_is_negligible(self):
        from power_analysis_math import compute_required_n
        result = compute_required_n(sigma=10.0, delta=1.0)  # d = 0.1
        assert result["effect_tag"] == "Negligible", (
            f"d=0.1 should be 'Negligible' per Cohen (1988), got {result['effect_tag']!r}."
        )

    def test_no_very_large_label_exists(self):
        """'Very large' is not a Cohen (1988) label — it must not appear."""
        from power_analysis_math import compute_required_n
        for delta in [1, 5, 8, 10, 20]:
            result = compute_required_n(sigma=10.0, delta=float(delta))
            assert result["effect_tag"] != "Very large", (
                f"'Very large' is not a valid Cohen (1988) label. "
                f"Got it for delta={delta}, sigma=10 (d={delta/10:.1f})."
            )


# ══════════════════════════════════════════════════════════════════════════════
# BUG 4 — dataset_health.py: pooled std unweighted (wrong for unequal groups)
# Expected: proper Cochran pooled std = sqrt(Σ(n_i-1)*s_i² / Σ(n_i-1))
# ══════════════════════════════════════════════════════════════════════════════

class TestBug4PooledStd:
    """
    Two replicate groups with very different sizes and variances:
      Group A: n=2, values [0, 2]  → s² = 2,   dof = 1
      Group B: n=6, values [0,0,0,0,0,10] → s² = 16.67, dof = 5

    Proper pooled s² = (1*2 + 5*16.67) / 6 = 15.0,  pooled s = 3.873
    Old formula:       sqrt((2 + 16.67) / 2)         = sqrt(9.33) = 3.055

    The difference is large enough to distinguish them in a test.
    """

    def _make_df_with_replicates(self):
        rows = [
            # Group A: 2 reps at param=0, small variance
            {"param": 0, "y": 0.0},
            {"param": 0, "y": 2.0},
            # Group B: 6 reps at param=1, large variance
            {"param": 1, "y": 0.0},
            {"param": 1, "y": 0.0},
            {"param": 1, "y": 0.0},
            {"param": 1, "y": 0.0},
            {"param": 1, "y": 0.0},
            {"param": 1, "y": 10.0},
        ]
        return pd.DataFrame(rows)

    def test_pooled_std_is_dof_weighted(self):
        """
        Proper pooled std should be ~3.87 (dominated by the larger group B).
        The unweighted formula returns ~3.06.
        """
        from dataset_health import _pooled_noise_std
        df = self._make_df_with_replicates()
        n_groups, pooled = _pooled_noise_std(df, ["param"], "y")

        assert n_groups == 2, f"Expected 2 groups, got {n_groups}"
        assert pooled is not None, "pooled_std must not be None"

        # Proper Cochran pooled:
        # Group A: n=2, s²=2.0, dof=1
        # Group B: n=6, s²=16.667, dof=5
        # pooled_s² = (1*2 + 5*16.667) / (1+5) = 85.333/6 = 14.222
        # pooled_s  = sqrt(14.222) ≈ 3.771
        expected = math.sqrt((1 * 2.0 + 5 * (pd.Series([0,0,0,0,0,10.0]).var(ddof=1))) / 6)
        assert abs(pooled - expected) < 0.05, (
            f"Pooled std = {pooled:.4f}, expected {expected:.4f} (DOF-weighted). "
            "The old formula ignores group sizes → different result for unequal groups."
        )

    def test_equal_group_sizes_unchanged(self):
        """When all groups have equal size, the two formulas agree."""
        from dataset_health import _pooled_noise_std
        rows = [
            {"param": 0, "y": 1.0}, {"param": 0, "y": 3.0},   # s²=2
            {"param": 1, "y": 5.0}, {"param": 1, "y": 9.0},   # s²=8
        ]
        df = pd.DataFrame(rows)
        n_groups, pooled = _pooled_noise_std(df, ["param"], "y")
        # With equal sizes (n=2 each): both formulas give sqrt((2+8)/2) = sqrt(5)
        expected = math.sqrt(5.0)
        assert n_groups == 2
        assert pooled is not None
        assert abs(pooled - expected) < 0.01, (
            f"Equal-size groups: expected {expected:.4f}, got {pooled:.4f}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# BUG 5 — surrogate_quality.py: status values not in documented set
# Expected: status is always one of the 6 valid tier strings.
# ══════════════════════════════════════════════════════════════════════════════

class TestBug5StatusTiers:
    VALID_STATUSES = {"strong", "good", "useful", "moderate", "weak", "insufficient"}
    # "poor" was documented in old docstring but is not in the code
    INVALID_STATUSES = {"poor"}

    def test_insufficient_status_valid(self, tmp_path):
        from parameter_config import (
            ObjectiveConfig, ParameterConfig, ParameterType, StudyConfig,
        )
        from optuna_builder import build_study
        from surrogate_quality import compute_surrogate_quality
        cfg = StudyConfig(
            parameters=[ParameterConfig("x", ParameterType.FLOAT,
                                        full_min=0.0, full_max=1.0)],
            objectives=[ObjectiveConfig("y", "minimize")],
            sampler_name="Random",
        )
        study = build_study(cfg, str(tmp_path / "s5.db"), "s5")
        result = compute_surrogate_quality(study, cfg)
        assert result["status"] in self.VALID_STATUSES, (
            f"Status {result['status']!r} not in documented set {self.VALID_STATUSES}"
        )
        assert result["status"] not in self.INVALID_STATUSES, (
            f"Status {result['status']!r} is a stale undocumented value."
        )

    def test_fitted_status_valid(self, tmp_path):
        from parameter_config import (
            ObjectiveConfig, ParameterConfig, ParameterType, StudyConfig,
        )
        from optuna_builder import build_study, load_historical_trials
        from surrogate_quality import compute_surrogate_quality
        cfg = StudyConfig(
            parameters=[ParameterConfig("x", ParameterType.FLOAT,
                                        full_min=0.0, full_max=1.0)],
            objectives=[ObjectiveConfig("y", "minimize")],
            sampler_name="Random",
        )
        study = build_study(cfg, str(tmp_path / "s5b.db"), "s5b")
        rng = np.random.default_rng(1)
        vals = rng.uniform(0, 1, 15)
        trials = [{"params": {"x": float(v)}, "values": [float(v)]}
                  for v in vals]
        load_historical_trials(study, trials, cfg)
        result = compute_surrogate_quality(study, cfg)
        assert result["status"] in self.VALID_STATUSES, (
            f"Status {result['status']!r} not in documented set {self.VALID_STATUSES}"
        )
        assert result["status"] not in self.INVALID_STATUSES


# ══════════════════════════════════════════════════════════════════════════════
# BUG 7 — optuna_builder.py: negative offset can flip parameter signs
# Expected: free parameters must remain non-negative after constraint projection.
# ══════════════════════════════════════════════════════════════════════════════

class TestBug7NegativeOffsetConstraint:
    """
    Constraint: A - B = 0 (i.e., A must equal B).
    If A = 0.3 and B = 0.8, offset = A - B_free = 0.3 (with residual=B).
    Wait — let's construct a case where the residual would be negative without
    the fix.

    Use: expression = "A + B", target = 1.0, residual = B.
    Set A = 1.5 (exceeds target). Without fix: scale = 1.0 / 1.5 = 0.667 > 0 → OK.

    Actually to trigger a negative scale we need offset < 0.
    Use: expression = "A - B", target = 0.0, residual = B, with A = -0.5.
    Then offset = A - 0 = -0.5, coeff = -1.
    residual_val = (0.0 - (-0.5)) / (-1) = -0.5.
    residual_val < 0: scale = 0.0 / (-0.5) = 0.0 → params[A] = 0.0 (OK with fix).

    Simpler: use A + B = 1, residual = B, A = -0.3.
    offset = A + 0 = -0.3. coeff = 1. residual_val = (1 - (-0.3)) / 1 = 1.3 > 0.
    No negative trigger here.

    The trigger is when offset < 0 and residual_val < 0:
    expression = "A + B", target = 0.5, residual = B, A = 0.8.
    offset = 0.8, coeff = 1, residual = (0.5 - 0.8) / 1 = -0.3.
    Then scale = 0.5 / 0.8 = 0.625 → A = 0.8 * 0.625 = 0.5.
    B = 0, sum = 0.5. ✓ No sign flip here either.

    The sign flip happens when offset itself is negative:
    expression = "A + B", target = 1.0, A = -0.5 (some params CAN be negative
    for float parameters with negative ranges).
    offset = -0.5. coeff = 1. residual = (1 - (-0.5)) / 1 = 1.5 > 0.
    residual_val > 0, so we don't enter the negative branch. OK.

    For it to actually go negative:
    expression = "A + B", target = 1.0, residual = B, A = 2.0.
    offset = 2.0, coeff = 1, residual_val = (1 - 2.0)/1 = -1.0 < 0.
    free_in_expr = ["A"], scale = 1.0 / 2.0 = 0.5. params["A"] = 2.0 * 0.5 = 1.0.
    residual_val = 0. sum = 1 + 0 = 1. ✓ No negative here.

    The sign flip requires offset < 0:
    expression = "A - B", target = 1.0, residual = B, A = 0.3.
    With B=0: offset = A - 0 = 0.3. coeff of residual = ParameterConstraint.eval_expr("A-B", {A:0, B:1}) - ParameterConstraint.eval_expr("A-B", {A:0, B:0}) = (0-1) - (0-0) = -1.
    residual_val = (1.0 - 0.3) / (-1) = -0.7 < 0.
    offset = 0.3 > 0, so scale = 1.0 / 0.3 = 3.33 → A = 0.3 * 3.33 = 1.0.
    residual_val = 0. ✓ OK — A is positive.

    Actually to get a negative parameter we need A < 0 after scaling. This
    happens if A < 0 to begin with (possible for float params that allow negatives).
    expression = "A + B = 1", A = 0.8 → residual = B = 0.2. That's normal.
    expression = "A + B = 1", A = 1.5 → scale = 1.0/1.5 → A = 1.0, B = 0. OK.

    Hmm, to get a negative scale we need offset < 0. Let me think of a real case.

    expression = "-(A) + B = 0", target = 0, residual = B, A = 0.5.
    Wait, the expressions only allow the basic ops +, -, *, /, **.
    
    expression = "B - A", target = 0, residual = B.
    offset (B=0): B - A evaluated with B=0 and A=0.5 = 0 - 0.5 = -0.5.
    coeff (B=1, A=0): B-A with B=1,A=0 = 1 - (B=0,A=0) = 1 - 0 = 1.
    residual_val = (0.0 - (-0.5)) / 1 = 0.5 > 0. → OK, no negative.

    Let me try: expression = "A * B", target = 1.0, residual = B, A = 0.5.
    offset (B=0): A * B = 0.5 * 0 = 0. coeff (B=1,A=0): A*B = 0*1 = 0 (!)
    abs(coeff) < 1e-12 → coeff = 1. residual_val = 1.0/1 = 1.0 > 0. OK.

    For the actual negative-scale trigger:
    expression = "A + B", target = 1.0, residual = B, with A = 2.0, BUT
    also suppose another parameter C is free in expression too.
    Wait — in the code, only "free_in_expr" (params that are NOT residual) get
    rescaled. If the offset is from a param that overflows, offset > target.
    
    For offset < 0 we need the non-residual params to sum to a negative value.
    That requires a parameter with negative current value.
    
    For float params with full_min < 0: entirely possible.
    expression = "A + B = 1", A = -0.5 (from a param allowed in [-1, 1]).
    offset = -0.5. coeff = 1. residual = (1 - (-0.5)) / 1 = 1.5 > 0. OK.
    But scale = 1.0 / (-0.5) = -2.0 IF we were in the negative-residual branch.
    We're not (residual > 0).

    Actually I realize: offset < 0 means residual > target, not < 0.
    The sign flip branch is only reached when residual_val < 0.
    residual_val = (target - offset) / coeff.
    For residual_val < 0: (target - offset) / coeff < 0.
    If coeff > 0: target < offset → free params sum exceeds target.
    Then scale = target / offset.
    If offset > 0 (normal): scale > 0 (since target > 0 normally). No flip.
    If offset < 0 (free params sum is negative): scale = positive/negative < 0. FLIP!

    Example that triggers it:
    expression = "A + B", target = 1.0, residual = B.
    A is a float param that can be negative: A = -0.5.
    offset (B=0) = A = -0.5. coeff = 1. residual_val = (1-(-0.5))/1 = 1.5 > 0. 
    residual_val > 0, so we set B = 1.5. No flip. Good.

    Wait, to trigger the negative branch we need residual_val < 0:
    (target - offset) / coeff < 0.
    With coeff=1: target < offset.
    So offset > target. For offset < 0, we'd need target < 0.

    For the specific case to get a negative rescale:
    target < 0, offset < 0, offset > target (less negative than target).
    E.g., target = -0.5, offset = -0.3. residual_val = (-0.5 - (-0.3)) / 1 = -0.2 < 0.
    scale = target / offset = -0.5 / -0.3 = 1.667 > 0. No flip!

    For scale < 0: target and offset must have opposite signs.
    target > 0, offset < 0: scale = positive/negative < 0. FLIP!
    With residual_val < 0: (target - offset) / coeff < 0 → target < offset (with coeff=1)
    → target < offset. If offset < 0, then target < offset < 0 → target < 0.
    That contradicts target > 0.

    target < 0, offset > 0:
    residual_val = (target - offset) / 1 < 0. ✓ residual_val < 0 triggered.
    scale = target / offset = negative/positive < 0. FLIP!

    So the bug triggers when: target < 0 AND offset (sum of free params) > 0.

    Example: expression = "A + B = -1", target = -1.
    A = 0.3, residual = B.
    offset = 0.3. residual_val = (-1 - 0.3)/1 = -1.3 < 0.
    scale = -1.0 / 0.3 = -3.33.
    params["A"] = 0.3 * (-3.33) = -1.0 (negative! and very different from 0.3)

    This IS a real case but involves a negative target, which is unusual for
    compositional constraints. Let's test it.
    """

    def test_no_negative_params_after_constraint(self):
        """
        Constraint with negative target: expression = 'A + B', target = -1.0.
        A = 0.3. After fix, params must remain valid (not flip sign).
        Without fix: scale = -1.0/0.3 = -3.33 → A becomes -1.0 (bug).
        With fix: guard prevents negative scale; A stays at 0.3, B = 0.
        """
        from optuna_builder import _apply_equality_constraint
        from parameter_config import ParameterConstraint

        c = ParameterConstraint(
            name="test_constr",
            expression="A + B",
            operator="=",
            target=-1.0,
            residual_param="B",
        )
        params = {"A": 0.3, "B": 0.0}
        _apply_equality_constraint(params, c)

        assert params["A"] >= 0 or params["A"] == 0.3, (
            f"Free parameter A flipped to {params['A']:.4f} due to negative-scale bug. "
            "Fix: guard scale > 0 before applying proportional rescaling."
        )

    def test_normal_compositional_constraint_still_works(self):
        """Normal use case (target=1, all positive) must still produce correct sum."""
        from optuna_builder import _apply_equality_constraint
        from parameter_config import ParameterConstraint

        c = ParameterConstraint(
            name="composition",
            expression="A + B + C",
            operator="=",
            target=1.0,
            residual_param="C",
        )
        params = {"A": 0.4, "B": 0.3, "C": 0.0}
        _apply_equality_constraint(params, c)

        total = params["A"] + params["B"] + params["C"]
        assert abs(total - 1.0) < 1e-9, (
            f"Compositional constraint not satisfied: A+B+C = {total:.6f} ≠ 1.0"
        )
        assert params["C"] >= 0, f"Residual C = {params['C']} is negative"


# ══════════════════════════════════════════════════════════════════════════════
# BUG 8 — doe_math.py: sobol_next_power_of_2 defined but not used in
#          _generate_sobol (which reimplements the same logic inline)
# Expected: the public function is actually used (or removed).
# ══════════════════════════════════════════════════════════════════════════════

class TestBug8DeadCode:
    def test_sobol_next_power_of_2_is_used_or_removed(self):
        """
        sobol_next_power_of_2() must either be called inside _generate_sobol
        or not exist at all (removed as dead code).
        It must NOT be a public function that is silently bypassed by its own
        module.
        """
        import doe_math
        import inspect

        source = inspect.getsource(doe_math._generate_sobol)
        fn_exists = hasattr(doe_math, "sobol_next_power_of_2")

        if fn_exists:
            # If the function exists, it must be called in _generate_sobol
            assert "sobol_next_power_of_2" in source, (
                "sobol_next_power_of_2() is defined as public API but never called "
                "inside _generate_sobol(). Either use it or remove it."
            )


# ══════════════════════════════════════════════════════════════════════════════
# BUG 10 — doe_math.py: coverage_metrics random baseline uses data-range
#           normalization → invalid comparison for designs that don't span [0,1]
# Expected: maximin_distance for a known LHS design is not worse than random.
# ══════════════════════════════════════════════════════════════════════════════

class TestBug10CoverageMetrics:
    """
    For a perfect LHS design, maximin_distance should be better than (or at
    least equal to) the random reference. If normalization is wrong, a good
    design can appear worse than random.
    """

    def test_lhs_maximin_not_worse_than_random_reference(self):
        from doe_math import generate_doe, coverage_metrics
        from parameter_config import (
            ObjectiveConfig, ParameterConfig, ParameterType, StudyConfig,
        )
        cfg = StudyConfig(
            parameters=[
                ParameterConfig("x1", ParameterType.FLOAT, full_min=0.0, full_max=1.0),
                ParameterConfig("x2", ParameterType.FLOAT, full_min=0.0, full_max=1.0),
            ],
            objectives=[ObjectiveConfig("y", "minimize")],
        )
        df, _ = generate_doe(cfg, n_points=20, strategy="LHS", seed=42)
        metrics = coverage_metrics(df)

        assert metrics["maximin_distance"] is not None
        assert metrics["random_maximin_ref"] is not None
        # LHS is designed to be better than random — it should not be much worse
        # (allow 20% slack for small N sampling variance)
        lhs_mm = metrics["maximin_distance"]
        rand_mm = metrics["random_maximin_ref"]
        assert lhs_mm > rand_mm * 0.8, (
            f"LHS maximin ({lhs_mm:.4f}) is much worse than random ref ({rand_mm:.4f}). "
            "Possibly a normalization bug in coverage_metrics."
        )


# ══════════════════════════════════════════════════════════════════════════════
# BUG 11 — contextual_sampler.py: LHS candidates ignore dead regions
# Expected: suggestions must lie within allowed_subranges.
# ══════════════════════════════════════════════════════════════════════════════

class TestBug11ContextualSamplerDeadRegions:
    def test_suggestions_within_allowed_subranges(self, tmp_path):
        """
        With a dead region [5, 7] on param x, all contextual suggestions
        must have x in [0, 5] or [7, 10].
        """
        from parameter_config import (
            AllowedSubRange, ContextConfig, ObjectiveConfig,
            ParameterConfig, ParameterType, StudyConfig,
        )
        from optuna_builder import build_study, load_historical_trials
        from contextual_sampler import ContextualSurrogate

        cfg = StudyConfig(
            parameters=[
                ParameterConfig(
                    name="x",
                    ptype=ParameterType.FLOAT,
                    full_min=0.0,
                    full_max=10.0,
                    allowed_subranges=[
                        AllowedSubRange(0.0, 5.0),
                        AllowedSubRange(7.0, 10.0),
                    ],
                )
            ],
            objectives=[ObjectiveConfig("y", "minimize")],
            context_variables=[ContextConfig("humidity")],
            sampler_name="Random",
        )

        study = build_study(cfg, str(tmp_path / "ctx.db"), "ctx_study")
        rng = np.random.default_rng(7)

        # Seed with enough trials (MIN_TRIALS = 15)
        trials = []
        for _ in range(20):
            x_val = rng.choice([rng.uniform(0, 5), rng.uniform(7, 10)])
            trials.append({
                "params": {"x": float(x_val)},
                "values": [float(x_val)],
                "user_attrs": {"ctx_humidity": float(rng.uniform(40, 80))},
            })
        load_historical_trials(study, trials, cfg)

        surrogate = ContextualSurrogate(cfg)
        if not surrogate.fit(study):
            pytest.skip("Insufficient data for contextual surrogate (should not happen)")

        suggestions = surrogate.suggest({"humidity": 60.0}, n_return=20)

        for sug in suggestions:
            x = sug["x"]
            in_dead = 5.0 < x < 7.0
            assert not in_dead, (
                f"Suggestion x={x:.4f} falls in dead zone (5, 7). "
                "Contextual sampler does not respect allowed_subranges."
            )


# ══════════════════════════════════════════════════════════════════════════════
# BUG 12 — csv_loader.py: comma-stripping can corrupt categorical columns
# Expected: a column like ["Cat,A", "Cat,B"] must NOT be recast to float.
# ══════════════════════════════════════════════════════════════════════════════

class TestBug12CommaStripCorruption:
    def test_categorical_column_with_commas_not_corrupted(self):
        """
        A categorical column whose values happen to look numeric after comma
        removal must not be silently cast to float when <95% of values parse.
        """
        from csv_loader import _clean_dataframe

        # 8 out of 10 values look numeric after removing comma → 80% threshold
        # triggers in old code but should not in fixed code (95% threshold).
        data = {
            "material": ["Al", "Cu", "1,000", "2,000", "3,000", "4,000",
                          "5,000", "6,000", "7,000", "8,000"],
            "y": list(range(10)),
        }
        df = pd.DataFrame(data)
        result = _clean_dataframe(df)

        # "Al" and "Cu" cannot be numeric — column must stay as object dtype
        assert result["material"].dtype == object, (
            f"Column 'material' was cast to {result['material'].dtype} — "
            "comma-stripping corrupted a categorical column. "
            "Fix: raise threshold from 80% to 95% and require n >= 10."
        )

    def test_fully_numeric_column_with_comma_thousands_separator(self):
        """
        A column like ["1,000", "2,000", "3,000"] (pure thousands-sep)
        should still be coerced to float (all 100% numeric after stripping).
        """
        from csv_loader import _clean_dataframe

        data = {
            "value": ["1,000", "2,000", "3,000", "4,000", "5,000",
                      "6,000", "7,000", "8,000", "9,000", "10,000"],
            "y": list(range(10)),
        }
        df = pd.DataFrame(data)
        result = _clean_dataframe(df)

        assert pd.api.types.is_numeric_dtype(result["value"]), (
            "A fully numeric column with thousands-separator commas must still "
            "be coerced to float."
        )
        assert float(result["value"].iloc[0]) == 1000.0
