"""按业务组选定排杯风险评分。

样本分布漂移后，旧的组内基线评分可能漏检；但新回执稀少时贸然换成新模型
评分，又可能把别组的高风险批次挤出排杯额度。因此每个组的评分来源都要在
**同一批未参与训练或校准的回放回执**上对打后再决定：

* ``trained``    —— 回放样本与类别充分，且新评分不显著劣于旧评分，采用新评分；
* ``incumbent``  —— 旧评分仍可信但新评分不占优，继续沿用旧组内基线评分；
* ``untrusted``  —— 该组缺少可信评分，整组转人工复核，不参与自动排杯。

回放回执沿用 ``roast_reassessment.paired`` 的时点过滤：只接受发生日落入回放
段、且结果确认日不晚于快照日前一日的回执，试算日之后补录的回执无法进入
任何一组的回放证据。
"""

from collections import defaultdict
from dataclasses import dataclass

from ..settings import GROUPS

# 组内回放最少回执数；低于该数时新旧对打都不具说服力。
MIN_GROUP_REPLAY = 16
# 组内回放至少要出现的正、负类样本数，单类数据无法区分排序能力。
MIN_GROUP_CLASS = 1
# 新评分相对旧评分允许的 Brier 损失劣化幅度，超过则保留旧评分。
SWITCH_TOLERANCE = 0.015


@dataclass(frozen=True)
class GroupScorePolicy:
    cohort: str
    mode: str
    reason: str
    replay_support: int
    replay_positive: int
    replay_negative: int
    trained_loss: float | None
    incumbent_loss: float | None
    drift_status: str | None

    @property
    def trusted(self) -> bool:
        return self.mode in {"trained", "incumbent"}


def _loss(rows):
    if not rows:
        return None
    return sum((row.actual - row.predicted) ** 2 for row in rows) / len(rows)


def _baseline_loss(rows):
    if not rows:
        return None
    return sum((row.actual - row.incumbent) ** 2 for row in rows) / len(rows)


def select_group_policies(holdout, model, drift=None, *, cohorts=GROUPS):
    """在同一份回放回执上为每个组选定评分来源。

    ``holdout`` 是 ``paired(...)`` 产出的新旧配对评分，调用方负责保证这些
    回执不来自训练段或校准段，且确认日早于试算快照日。
    """
    grouped = defaultdict(list)
    for row in holdout:
        grouped[row.group].append(row)
    drift = drift or {}
    policies = {}
    for cohort in cohorts:
        rows = grouped.get(cohort, [])
        support = len(rows)
        positive = sum(1 for row in rows if row.actual == 1)
        negative = support - positive
        trained_loss = _loss(rows)
        incumbent_loss = _baseline_loss(rows)
        drift_status = drift.get(cohort)
        has_prior = cohort in model.by_group
        model_ready = model.state is not None

        if support < MIN_GROUP_REPLAY:
            mode, reason = "untrusted", "REPLAY_LOW_SUPPORT"
        elif positive < MIN_GROUP_CLASS or negative < MIN_GROUP_CLASS:
            mode, reason = "untrusted", "REPLAY_SINGLE_CLASS"
        elif not has_prior:
            mode, reason = "untrusted", "NO_GROUP_PRIOR"
        elif not model_ready:
            # 模型不可用时旧基线仍是有限概率，沿用旧评分而非转人工。
            mode, reason = "incumbent", "MODEL_UNAVAILABLE"
        elif trained_loss <= incumbent_loss + SWITCH_TOLERANCE:
            mode, reason = "trained", "REPLAY_FAVORS_TRAINED"
        else:
            mode, reason = "incumbent", "REPLAY_FAVORS_INCUMBENT"

        policies[cohort] = GroupScorePolicy(
            cohort,
            mode,
            reason,
            support,
            positive,
            negative,
            trained_loss,
            incumbent_loss,
            drift_status,
        )
    return policies


def policy_card(policies) -> dict:
    return {
        "min_group_replay": MIN_GROUP_REPLAY,
        "switch_tolerance": SWITCH_TOLERANCE,
        "shared_holdout": "同一回放段回执，未参与训练或校准",
        "groups": {
            cohort: {
                "mode": policy.mode,
                "reason": policy.reason,
                "trusted": policy.trusted,
                "replay_support": policy.replay_support,
                "replay_positive": policy.replay_positive,
                "replay_negative": policy.replay_negative,
                "trained_loss": policy.trained_loss,
                "incumbent_loss": policy.incumbent_loss,
                "drift_status": policy.drift_status,
            }
            for cohort, policy in sorted(policies.items())
        },
    }
