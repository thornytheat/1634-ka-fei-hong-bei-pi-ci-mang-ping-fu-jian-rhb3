# 模块与边界验证

所属领域 AI/ML，子方向 传统ML。

## 功能模块

| 序号 | 模块 | 职责 | 实现 | 测试 |
| --- | --- | --- | --- | --- |
| M1 | roast_batch_slips | 单据接入与时点裁决 | `src/roastsheet/roast_batch_slips/service.py` | `tests/test_roast_batch_slips.py` |
| M2 | cup_signatures | 业务特征与时点档案 | `src/roastsheet/cup_signatures/service.py` | `tests/test_cup_signatures.py` |
| M3 | cupping_gaussian | 训练、估计与基线 | `src/roastsheet/cupping_gaussian/service.py` | `tests/test_cupping_gaussian.py` |
| M4 | roast_reassessment | 时间回放与核验 | `src/roastsheet/roast_reassessment/service.py` | `tests/test_roast_reassessment.py` |
| M5 | origin_months | 群组偏移与可信分派 | `src/roastsheet/origin_months/service.py` | `tests/test_origin_months.py` |
| M6 | blind_panels | 业务锁、组级评分选定与资源分派 | `src/roastsheet/blind_panels/service.py`、`src/roastsheet/blind_panels/score_policy.py` | `tests/test_blind_panels.py`、`tests/test_score_policy.py`、`tests/test_group_score_selection.py` |
| M7 | roast_trace | 逐单证据与资源守恒 | `src/roastsheet/roast_trace/service.py` | `tests/test_roast_trace.py` |
| M8 | batch_disposition | 版本登记与追溯 | `src/roastsheet/batch_disposition/service.py` | `tests/test_batch_disposition.py` |

## 易错边界

| 用例 | 业务后果 | 处理位置 | 验证位置 |
| --- | --- | --- | --- |
| TRAP-14 | 同版本异值隔离，较旧修订不能复活 | `src/roastsheet/roast_batch_slips/service.py` | `tests/test_roast_batch_slips.py::test_conflicting_revision_is_quarantined` |
| TRAP-19 | 业务锁优先，未获准的单据不消耗资源 | `src/roastsheet/blind_panels/service.py` | `tests/test_blind_panels.py::test_prohibited_entries_never_spend` |
| TRAP-26 | 使用过期版本登记被拒，保留前次结果 | `src/roastsheet/batch_disposition/service.py` | `tests/test_batch_disposition.py::test_stale_generation_keeps_prior` |
| TRAP-32 | 零方差业务特征仍有有界尺度 | `src/roastsheet/cup_signatures/service.py` | `tests/test_cup_signatures.py::test_zero_variance_uses_unit_scale` |
| TRAP-42 | 训练冻结后到达的单据或回执不会回填 | `src/roastsheet/cup_signatures/service.py` | `tests/test_cup_signatures.py::test_future_and_late_measurements_do_not_fit` |
| TRAP-43 | 训练与独立回放的单据按时段隔离 | `src/roastsheet/roast_reassessment/service.py` | `tests/test_roast_reassessment.py::test_holdout_separates_ordered_periods` |
| TRAP-44 | 稀疏或常量参考出现越界值时拦住自动分派 | `src/roastsheet/origin_months/service.py` | `tests/test_origin_months.py::test_constant_distribution_detects_outside` |
| TRAP-53 | 同批重排仍得到相同证据和决策 | `src/roastsheet/roast_trace/service.py` | `tests/test_roast_trace.py::test_report_is_permutation_invariant` |
| TRAP-54 | 单笔推理与合并调用的结果一致 | `src/roastsheet/cupping_gaussian/service.py` | `tests/test_cupping_gaussian.py::test_score_is_batch_invariant` |
| TRAP-61 | 回放稀疏或单类时没有可信评分，整组转人工且不占额度 | `src/roastsheet/blind_panels/score_policy.py` | `tests/test_score_policy.py::test_thin_replay_is_untrusted_and_routes_to_manual` |
| TRAP-62 | 新评分须在同一回放段不劣于旧评分才切换，避免挤掉别组高风险批次 | `src/roastsheet/blind_panels/score_policy.py` | `tests/test_score_policy.py::test_incumbent_kept_when_new_score_is_worse_beyond_tolerance` |
| TRAP-63 | 试算日后补录的回执/测量不进入回放，不改变当日排杯 | `src/roastsheet/engine.py`、`src/roastsheet/roast_batch_slips/service.py` | `tests/test_group_score_selection.py::test_backfilled_outcomes_after_snapshot_never_enter_replay` |
