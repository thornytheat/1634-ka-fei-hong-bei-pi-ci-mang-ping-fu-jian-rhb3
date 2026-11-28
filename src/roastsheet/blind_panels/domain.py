from math import ceil

from ..settings import ACTION_LABEL, FIELD_BOUNDS
from .contracts import Request


def project_request(card, gate, calendar_day=None) -> Request:
    record = card.signal.record
    values = {
        key: record.reported[key]
        if record.reported.get(key) is not None
        else (lo + hi) / 2
        for key, (lo, hi) in FIELD_BOUNDS.items()
    }
    development = values["development"]
    color = values["color"]
    rest_hr = values["rest_hr"]
    retained = values["retained"]
    shipped = values["shipped"]
    score = card.estimate if gate.allowed else card.prior
    blocked = shipped >= 1 or retained < 32 or rest_hr < 12
    priority = (
        max(0, score - 0.11) * (0.85 + retained / 150) * (1 + abs(color - 65) / 48)
    )
    units = 1 + int(retained < 58) + int(abs(development - 18) > 5)
    status = "candidate"
    reason = "RULE_ELIGIBLE"
    details = ()
    if blocked and all(
        record.reported.get(k) is not None for k in ("rest_hr", "retained", "shipped")
    ):
        status, reason, details = (
            "held",
            "BUSINESS_LOCK",
            ("已出库、留样不足或尚在养豆期",),
        )
    elif not gate.allowed:
        status, reason, details = "manual", "TRUST_REVIEW", gate.reasons
    elif priority <= 0:
        status, reason, details = "monitor", "BELOW_ACTION", ("预计收益未达到处置阈值",)

    return Request(
        record.case_id,
        record.group,
        record.day if calendar_day is None else calendar_day,
        record.clock,
        record.group,
        units,
        round(score, 7),
        card.lower if gate.allowed else None,
        card.upper if gate.allowed else None,
        round(priority, 7),
        gate.source,
        status,
        reason,
        details,
        ACTION_LABEL,
    )


def resource_limit(day_budget: int) -> int:
    return max(1, day_budget * 2 // 3)
