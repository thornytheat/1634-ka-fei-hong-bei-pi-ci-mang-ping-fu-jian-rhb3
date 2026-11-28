"""组级评分策略在完整试算链路中的行为。"""

from copy import deepcopy

from roastsheet.blind_panels.score_policy import MIN_GROUP_REPLAY
from roastsheet.engine import plan
from roastsheet.roast_reassessment.service import split
from roastsheet.settings import DEFAULT_DAY, GROUPS


def _thinned_packet(packet, cohort, keep):
    """只保留某组回放段内 keep 份回执，使其回放样本低于可信门限。"""
    bounds = split(DEFAULT_DAY)
    window = {
        row["case_id"]
        for row in packet["observations"]
        if row["group"] == cohort
        and bounds.calibrate_before <= row["day"] < bounds.validate_before
    }
    linked = window & {row["case_id"] for row in packet["outcomes"]}
    removed = set(sorted(linked)[keep:])
    thinned = deepcopy(packet)
    thinned["outcomes"] = [
        row for row in thinned["outcomes"] if row["case_id"] not in removed
    ]
    return thinned, len(linked) - len(removed)


def test_untrusted_group_goes_manual_while_other_groups_keep_competing(packet):
    target = GROUPS[3]
    thinned, remaining = _thinned_packet(packet, target, MIN_GROUP_REPLAY - 8)
    assert remaining < MIN_GROUP_REPLAY
    body = plan(thinned).body

    policy = body["signal_ranges"]["score_policy"]["groups"][target]
    assert policy["mode"] == "untrusted"
    assert policy["reason"] == "REPLAY_LOW_SUPPORT"

    target_rows = [d for d in body["decisions"] if d["cohort"] == target]
    # 业务锁仍由业务规则决定；未被业务锁挡住的该组单据全部转人工。
    assert {d["status"] for d in target_rows} <= {"manual", "held"}
    assert all(
        d["source"] == "untrusted"
        for d in target_rows
        if d["status"] == "manual"
    )

    others = [d for d in body["decisions"] if d["cohort"] != target]
    assert any(d["status"] == "allocated" for d in others)
    # 不可信组一份自动额度都不占，排杯名额全部留给可信组。
    assert all(d["cohort"] != target for d in others if d["status"] == "allocated")
    trusted = {
        name
        for name, item in body["signal_ranges"]["score_policy"]["groups"].items()
        if item["trusted"]
    }
    assert target not in trusted and len(trusted) == len(GROUPS) - 1


def test_thin_group_does_not_change_sibling_group_policy(packet):
    target = GROUPS[3]
    baseline = plan(deepcopy(packet)).body
    thinned, _ = _thinned_packet(packet, target, MIN_GROUP_REPLAY - 8)
    changed = plan(thinned).body
    base_policy = baseline["signal_ranges"]["score_policy"]["groups"]
    new_policy = changed["signal_ranges"]["score_policy"]["groups"]
    for cohort in GROUPS:
        if cohort == target:
            continue
        assert new_policy[cohort]["mode"] == base_policy[cohort]["mode"]
        assert (
            new_policy[cohort]["replay_support"]
            == base_policy[cohort]["replay_support"]
        )


def test_backfilled_outcomes_after_snapshot_never_enter_replay(packet, report):
    # 给每个组的多笔历史单据追加试算日之后才确认的回执：若泄漏进回放，
    # 组内回放支持数会变化，策略与排杯也会跟着变。
    bounds = split(DEFAULT_DAY)
    window_ids = [
        row["case_id"]
        for row in packet["observations"]
        if bounds.calibrate_before <= row["day"] < bounds.validate_before
    ]
    for case_id in window_ids:
        packet["outcomes"].append(
            {
                "case_id": case_id,
                "available": DEFAULT_DAY + 5,
                "value": 1,
                "occurred": True,
            }
        )
    rerun = plan(packet).body
    assert rerun["decisions"] == report.body["decisions"]
    assert (
        rerun["signal_ranges"]["score_policy"]
        == report.body["signal_ranges"]["score_policy"]
    )
    assert rerun["intake"]["reasons"].get("LABEL_NOT_VISIBLE", 0) >= len(window_ids)


def test_late_observation_beyond_arrival_window_is_quarantined_from_trial(packet, report):
    # 试算日之后补录的测量（即使发生日落在候选窗口）不得进入当日排杯。
    packet["observations"].append(
        {
            "case_id": "ROAST-LATE-01",
            "group": GROUPS[0],
            "day": DEFAULT_DAY - 1,
            "arrived": DEFAULT_DAY + 4,
            "revision": 1,
            "clock": 40,
            "measurements": {
                "development": 18.0,
                "color": 65.0,
                "moisture": 10.7,
                "charge_temp": 190.0,
                "rest_hr": 40.0,
                "retained": 90.0,
                "shipped": 0,
            },
        }
    )
    rerun = plan(packet).body
    assert rerun["decisions"] == report.body["decisions"]
    assert "ROAST-LATE-01" not in rerun["row_evidence"]
    assert rerun["intake"]["reasons"].get("OUTSIDE_SNAPSHOT", 0) >= 1
    # 再验证超出一日入账窗口的补录同样隔离，不改变当日方案。
    packet["observations"].append(
        {
            "case_id": "ROAST-LATE-02",
            "group": GROUPS[0],
            "day": DEFAULT_DAY - 3,
            "arrived": DEFAULT_DAY,
            "revision": 1,
            "clock": 40,
            "measurements": {
                "development": 18.0,
                "color": 65.0,
                "moisture": 10.7,
                "charge_temp": 190.0,
                "rest_hr": 40.0,
                "retained": 90.0,
                "shipped": 0,
            },
        }
    )
    rerun = plan(packet).body
    assert rerun["decisions"] == report.body["decisions"]
    assert "ROAST-LATE-02" not in rerun["row_evidence"]
    assert rerun["intake"]["reasons"].get("AFTER_DECISION", 0) >= 1


def test_every_allocated_decision_has_trusted_group_score(report):
    body = report.body
    policies = body["signal_ranges"]["score_policy"]["groups"]
    for decision in body["decisions"]:
        if decision["status"] == "allocated":
            assert policies[decision["cohort"]]["trusted"]
            assert decision["source"] in {"trained", "incumbent"}
            assert not body["row_evidence"][decision["case_id"]]["trust_reasons"]


def test_trusted_incumbent_group_still_fills_cups(packet, monkeypatch):
    # 新评分在回放段明显劣化时，各组回退到可信旧基线，排杯不能因此停摆。
    from roastsheet.cupping_gaussian import service as gaussian
    from roastsheet.roast_reassessment import service as reassessment

    original = gaussian.score

    def degraded(model, signal, *, baseline=False):
        return original(model, signal, baseline=True) if baseline else 0.9

    monkeypatch.setattr(gaussian, "score", degraded)
    monkeypatch.setattr(reassessment, "score", degraded)
    body = plan(packet).body
    policies = body["signal_ranges"]["score_policy"]["groups"]
    assert {item["mode"] for item in policies.values()} == {"incumbent"}
    allocated = [d for d in body["decisions"] if d["status"] == "allocated"]
    assert allocated and all(d["source"] == "incumbent" for d in allocated)
    assert body["summary"]["used"] == body["summary"]["capacity"]
