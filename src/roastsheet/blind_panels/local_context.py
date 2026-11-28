from statistics import median


def _cup_distance(row):
    actual = row.record.reported
    if None in (actual["development"], actual["color"], actual["moisture"]):
        return None
    return (abs(actual["development"] - 18) + abs(actual["color"] - 65) / 4) * (
        1 + abs(actual["moisture"] - 10.5) / 10
    )


def context(current, neighbors, old, score):
    roast = current.record.reported
    hue = _cup_distance(current)
    prior = [dist for item in old if (dist := _cup_distance(item)) is not None]
    anchor = median(prior) if len(prior) >= 9 else None
    flag = bool(hue is not None and anchor is not None and hue > anchor * 1.5)
    rest = roast["rest_hr"] or 0
    samples = [
        row
        for row in neighbors
        if row.record.reported["retained"] is not None
        and row.record.reported["retained"] >= 46
        and row.record.reported["shipped"] == 0
    ]
    need = 32 + int(flag) * 18
    short = bool(flag and rest < 20 and (roast["retained"] or 0) < need)
    return {
        "decision": "新豆养豆及第二杯盲评留样要求未达" if short else "",
        "support": len(prior),
        "lot_cup_distance": hue,
        "reference_origin_variation": anchor,
        "required_retained_g": need,
        "cohort_blind_ready": len(samples),
        "estimated_quality_flag": score,
    }
