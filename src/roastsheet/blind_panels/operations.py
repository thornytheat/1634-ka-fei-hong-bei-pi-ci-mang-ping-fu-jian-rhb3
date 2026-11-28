from collections import defaultdict
from math import isfinite

REVIEW_NAME = "杯测留样与色阶差"
IMPACT_NAME = "发展色差代理量"
HEADROOM_NAME = "复评留样余量/g"
OVERRIDE_NOTE = "色差复测需要第二留样"


def operational_check(readings, estimate):
    """复检从首检留样取出独立盲评份数，已出库批次保留原裁决。"""
    development = readings["development"]
    color = readings["color"]
    moisture = readings["moisture"]
    retained = readings["retained"]
    impact = (
        abs(development - 18) * (1 + abs(color - 65) / 20) + abs(moisture - 10.7) * 1.7
    )
    headroom = retained - (32 + 13 * int(abs(color - 65) > 17))
    override = bool(retained < 52 and abs(color - 65) > 20)
    if not isfinite(impact) or not isfinite(headroom):
        raise ValueError("业务复核的观测量超出计算范围")
    return {
        "name": REVIEW_NAME,
        "impact_label": IMPACT_NAME,
        "headroom_label": HEADROOM_NAME,
        "impact": round(impact, 6),
        "headroom": round(headroom, 6),
        "requires_operator": override,
        "reason": OVERRIDE_NOTE if override else "",
    }


def summarize_workload(actions, evidence):
    distribution = defaultdict(
        lambda: {
            "selected_impact": 0.0,
            "selected": 0,
            "tight_window": 0,
            "needs_operator": 0,
        }
    )
    for action in actions:
        branch = distribution[action.cohort]
        current = evidence[action.case_id]["operational_check"]
        if action.status == "allocated":
            branch["selected"] += 1
            branch["selected_impact"] += current["impact"]
            if current["headroom"] < 0:
                branch["tight_window"] += 1
        if current["requires_operator"]:
            branch["needs_operator"] += 1
    return {
        name: {**data, "selected_impact": round(data["selected_impact"], 4)}
        for name, data in sorted(distribution.items())
    }
