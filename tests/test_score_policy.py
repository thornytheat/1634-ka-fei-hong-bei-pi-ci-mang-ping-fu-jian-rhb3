from types import SimpleNamespace

from roastsheet.blind_panels.score_policy import (
    MIN_GROUP_REPLAY,
    SWITCH_TOLERANCE,
    GroupScorePolicy,
    policy_card,
    select_group_policies,
)
from roastsheet.roast_reassessment.contracts import Paired


GROUPS = ("alpha", "beta", "gamma", "delta")


def fit_double(*, state=object(), groups=("alpha", "beta", "gamma", "delta")):
    return SimpleNamespace(
        state=state, by_group={name: 0.2 for name in groups}, incumbent=0.2
    )


def rows(cohort, n, *, positive, trained_loss, incumbent_loss=None):
    """构造指定 Brier 损失的配对回执：正类/负类各取一个重复评分。"""
    negative = n - positive
    if incumbent_loss is None:
        incumbent_loss = trained_loss + 0.02
    # 正类实际为 1：评分 1-sqrt(loss) 使 (1-p)^2 = loss；负类实际为 0。
    trained_pos = 1 - trained_loss**0.5
    trained_neg = trained_loss**0.5
    base_pos = 1 - incumbent_loss**0.5
    base_neg = incumbent_loss**0.5
    paired = []
    for index in range(n):
        is_pos = index < positive
        paired.append(
            Paired(
                f"{cohort}-{index}",
                cohort,
                1.0 if is_pos else 0.0,
                trained_pos if is_pos else trained_neg,
                base_pos if is_pos else base_neg,
                True,
            )
        )
    assert sum(1 for r in paired if r.actual == 1) == positive
    assert sum(1 for r in paired if r.actual == 0) == negative
    return paired


def test_trained_score_wins_shared_holdout_when_not_worse():
    holdout = rows("alpha", MIN_GROUP_REPLAY + 4, positive=5, trained_loss=0.10)
    policies = select_group_policies(holdout, fit_double(), cohorts=GROUPS)
    assert policies["alpha"].mode == "trained"
    assert policies["alpha"].reason == "REPLAY_FAVORS_TRAINED"
    assert policies["alpha"].trusted
    # 同一批回执同时喂给新旧评分，损失分别独立留痕。
    assert policies["alpha"].trained_loss < policies["alpha"].incumbent_loss


def test_incumbent_kept_when_new_score_is_worse_beyond_tolerance():
    holdout = rows(
        "alpha",
        MIN_GROUP_REPLAY + 4,
        positive=5,
        trained_loss=0.30,
        incumbent_loss=0.10,
    )
    policies = select_group_policies(holdout, fit_double(), cohorts=GROUPS)
    assert policies["alpha"].mode == "incumbent"
    assert policies["alpha"].reason == "REPLAY_FAVORS_INCUMBENT"
    assert policies["alpha"].trusted


def test_switch_tolerance_absorbs_small_new_score_regression():
    holdout = rows(
        "alpha",
        MIN_GROUP_REPLAY + 4,
        positive=5,
        trained_loss=0.10 + SWITCH_TOLERANCE,
        incumbent_loss=0.10,
    )
    policies = select_group_policies(holdout, fit_double(), cohorts=GROUPS)
    assert policies["alpha"].mode == "trained"


def test_thin_replay_is_untrusted_and_routes_to_manual():
    holdout = rows("alpha", MIN_GROUP_REPLAY - 1, positive=4, trained_loss=0.1)
    policies = select_group_policies(holdout, fit_double(), cohorts=GROUPS)
    assert policies["alpha"].mode == "untrusted"
    assert policies["alpha"].reason == "REPLAY_LOW_SUPPORT"
    assert not policies["alpha"].trusted


def test_single_class_replay_cannot_choose_a_score():
    holdout = rows("beta", MIN_GROUP_REPLAY + 4, positive=0, trained_loss=0.05)
    policies = select_group_policies(holdout, fit_double(), cohorts=GROUPS)
    assert policies["beta"].mode == "untrusted"
    assert policies["beta"].reason == "REPLAY_SINGLE_CLASS"


def test_missing_group_prior_is_untrusted_even_with_replay():
    holdout = rows("gamma", MIN_GROUP_REPLAY + 4, positive=5, trained_loss=0.1)
    model = fit_double(groups=("alpha", "beta", "delta"))
    policies = select_group_policies(holdout, model, cohorts=GROUPS)
    assert policies["gamma"].mode == "untrusted"
    assert policies["gamma"].reason == "NO_GROUP_PRIOR"


def test_unavailable_model_falls_back_to_incumbent_not_manual():
    holdout = rows("alpha", MIN_GROUP_REPLAY + 4, positive=5, trained_loss=0.1)
    policies = select_group_policies(
        holdout, fit_double(state=None), cohorts=GROUPS
    )
    assert policies["alpha"].mode == "incumbent"
    assert policies["alpha"].reason == "MODEL_UNAVAILABLE"


def test_each_cohort_gets_independent_policy_from_same_holdout():
    holdout = (
        rows("alpha", 20, positive=5, trained_loss=0.10)
        + rows("beta", 20, positive=5, trained_loss=0.30, incumbent_loss=0.10)
        + rows("gamma", 8, positive=3, trained_loss=0.10)
    )
    policies = select_group_policies(holdout, fit_double(), cohorts=GROUPS)
    assert policies["alpha"].mode == "trained"
    assert policies["beta"].mode == "incumbent"
    assert policies["gamma"].mode == "untrusted"
    # 完全没有回放回执的组同样缺少可信评分，不影响其他组排杯。
    assert policies["delta"].mode == "untrusted"
    assert policies["delta"].replay_support == 0
    trusted = {name for name, p in policies.items() if p.trusted}
    assert trusted == {"alpha", "beta"}


def test_drift_status_is_recorded_but_does_not_block_by_itself():
    holdout = rows("alpha", 20, positive=5, trained_loss=0.10)
    policies = select_group_policies(
        holdout, fit_double(), drift={"alpha": "REGIME_CHANGED"}, cohorts=GROUPS
    )
    assert policies["alpha"].mode == "trained"
    assert policies["alpha"].drift_status == "REGIME_CHANGED"


def test_policy_card_exposes_replay_evidence_for_every_group():
    policies = select_group_policies(
        rows("alpha", 20, positive=5, trained_loss=0.1), fit_double(), cohorts=GROUPS
    )
    card = policy_card(policies)
    assert set(card["groups"]) == set(GROUPS)
    entry = card["groups"]["alpha"]
    assert entry["trusted"] and entry["replay_support"] == 20
    assert isinstance(policies["alpha"], GroupScorePolicy)
