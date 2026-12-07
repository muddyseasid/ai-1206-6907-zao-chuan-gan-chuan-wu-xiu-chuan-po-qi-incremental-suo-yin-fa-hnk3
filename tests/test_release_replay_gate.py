from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from drydock_bay_index.dispatcher import DrydockDispatcher
from drydock_bay_index.release_replay_gate import (
    BATCH_REGULAR,
    BATCH_SPECIAL,
    DECISION_KEEP_INCUMBENT,
    DECISION_PROMOTE_CANDIDATE,
    GATE_BLOCKED_NO_LABELED_ORDERS,
    GATE_BLOCKED_REGRESSION,
    GATE_OK,
    GATE_STALE_REPLAY,
    RECEIPT_PUBLISHED,
    ReleaseReplayGate,
    ReplayWorkOrder,
    VERDICT_EMPTY_POOL_REGRESSION,
    VERDICT_EXCLUDED_BOTH_EMPTY,
    VERDICT_EXCLUDED_NO_LABELS,
    VERDICT_IMPROVED,
    VERDICT_REGRESSED,
    VERDICT_TIE,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_json(name: str) -> dict:
    return json.loads((ROOT / "sample_data" / name).read_text(encoding="utf-8"))


# 触发特种修船排序退化的待发增量：在大裕度坞室新增高匹配但未核签的泊位，精排将其顶到核签首位之前
SPECIAL_REGRESSION_DELTA = {
    "delta_id": "DLT-CAND-S9",
    "event_seq": 900,
    "op": "UPSERT",
    "bay_id": "DOCK-2A",
    "slot_id": "SLOT-2A-W50X",
    "vessel_alias": "IMO-9900009",
    "vessel_length_m": 250.0,
    "vessel_beam_m": 40.0,
    "draft_m": 11.0,
    "keel_load_tpm": 150.0,
    "required_crane_t": 200.0,
    "required_shore_kv": 6.6,
    "coating_humidity_limit": 72.0,
    "tugs_needed": 3,
    "start_ts": 1765260000,
    "end_ts": 1765400000,
    "work_tags": ["hull_blasting", "keel_plate"],
    "exposure_pos": 1,
    "propensity": 0.99,
}
# 仅常规召回改善的待发策略：改 rrf_k（旋转 config_hash）但不改变这些问单的相对次序
IMPROVEMENT_POLICY_OVERRIDE = {"rrf_k": 45.0}

IMPROVING_DELTA = {
    "delta_id": "DLT-CAND-R1",
    "event_seq": 200,
    "op": "UPSERT",
    "bay_id": "DOCK-3B",
    "slot_id": "SLOT-3B-W50",
    "vessel_alias": "IMO-9822001",
    "vessel_length_m": 205.0,
    "vessel_beam_m": 32.0,
    "draft_m": 7.8,
    "keel_load_tpm": 105.0,
    "required_crane_t": 110.0,
    "required_shore_kv": 3.3,
    "coating_humidity_limit": 80.0,
    "tugs_needed": 2,
    "start_ts": 1765260000,
    "end_ts": 1765604800,
    "work_tags": ["hull_blasting"],
    "exposure_pos": 1,
    "propensity": 0.95,
}

EMPTY_POOL_NOTICE = {
    "notice_id": "REV-CAND-BLOCK",
    "reason": "gate_overhaul",
    "typhoon_name": "",
    "bay_id": "DOCK-2A",
    "slot_id": "",
    "start_ts": 1765300000,
    "end_ts": 1765604800,
    "severity": "RED",
}

REGULAR_RECALL_ORDER = {
    "query_id": "Q-REG-RECALL",
    "batch_kind": BATCH_REGULAR,
    "relevance": {"SLOT-3B-W50": 3, "SLOT-2A-W49": 2, "SLOT-3A-W49": 1},
    "vessel_query": {
        "vessel_length_m": 200.0,
        "vessel_beam_m": 30.0,
        "draft_m": 8.0,
        "keel_load_tpm": 100.0,
        "required_crane_t": 100.0,
        "required_shore_kv": 3.3,
        "coating_humidity_limit": 80.0,
        "tugs_needed": 2,
        "desired_start_ts": 1765260000,
        "desired_end_ts": 1765600000,
        "work_tags": [],
        "top_k": 10,
    },
}

SPECIAL_ORDER_REGRESSION_ORDER = {
    "query_id": "Q-SPECIAL-ORDER",
    "batch_kind": BATCH_SPECIAL,
    "relevance": {"SLOT-3A-W49": 3, "SLOT-2A-W49": 2},
    "vessel_query": {
        "vessel_length_m": 250.0,
        "vessel_beam_m": 40.0,
        "draft_m": 11.0,
        "keel_load_tpm": 150.0,
        "required_crane_t": 200.0,
        "required_shore_kv": 6.6,
        "coating_humidity_limit": 72.0,
        "tugs_needed": 3,
        "desired_start_ts": 1765260000,
        "desired_end_ts": 1765400000,
        "work_tags": ["hull_blasting", "keel_plate"],
        "top_k": 6,
    },
}

SPECIAL_EMPTY_ORDER = {
    "query_id": "Q-SPECIAL-EMPTY",
    "batch_kind": BATCH_SPECIAL,
    "relevance": {"SLOT-2A-W49": 3},
    "vessel_query": {
        "vessel_length_m": 330.0,
        "vessel_beam_m": 52.0,
        "draft_m": 15.0,
        "keel_load_tpm": 210.0,
        "required_crane_t": 420.0,
        "required_shore_kv": 10.0,
        "coating_humidity_limit": 70.0,
        "tugs_needed": 5,
        "desired_start_ts": 1765300000,
        "desired_end_ts": 1765500000,
        "work_tags": ["scrubber_retrofit", "keel_plate"],
        "top_k": 6,
    },
}

UNLABELED_ORDER = {
    "query_id": "Q-REG-UNLABELED",
    "batch_kind": BATCH_REGULAR,
    "has_signed_labels": False,
    "relevance": {},
    "vessel_query": dict(REGULAR_RECALL_ORDER["vessel_query"]),
}


class _DispatcherHarness(unittest.TestCase):
    def _new_dispatcher(self) -> DrydockDispatcher:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        disp = DrydockDispatcher(
            db_path=Path(self._td.name) / "drydock.sqlite",
            ledger_path=Path(self._td.name) / "ledger.json",
        )
        self.addCleanup(disp.close)
        disp._last_delta_doc = _load_json("berth_delta_stream.json")
        disp._last_typhoon_doc = _load_json("typhoon_gate_notices.json")
        return disp

    def _policy(self, **overrides) -> dict:
        policy = json.loads((ROOT / "configs" / "drydock_policy.json").read_text())
        policy.update(overrides)
        return policy


class TestReleaseReplayGateVerdicts(_DispatcherHarness):
    def test_regular_recall_improvement_promotes_when_no_regression(self) -> None:
        disp = self._new_dispatcher()
        out = disp.run_release_replay(
            work_orders=[REGULAR_RECALL_ORDER],
            candidate_policy=self._policy(**IMPROVEMENT_POLICY_OVERRIDE),
            candidate_generation_id="gen-cand",
            replay_batch_id="rp-regular",
            k=6,
            candidate_extra_deltas=[IMPROVING_DELTA],
        )
        report = out["gate_report"]
        self.assertEqual(report["decision"], DECISION_PROMOTE_CANDIDATE)
        self.assertEqual(report["gate_status"], GATE_OK)
        verdict = report["regular_verdicts"][0]
        self.assertEqual(verdict["verdict"], VERDICT_IMPROVED)
        self.assertTrue(verdict["counted_in_decision"])
        # 待发版新增核签泊位 -> recall 0.667 -> 1.0
        self.assertGreater(verdict["candidate_recall"], verdict["incumbent_recall"])

    def test_special_repair_ranking_regression_blocks_switch(self) -> None:
        disp = self._new_dispatcher()
        out = disp.run_release_replay(
            work_orders=[SPECIAL_ORDER_REGRESSION_ORDER],
            candidate_policy=self._policy(),
            candidate_generation_id="gen-cand",
            replay_batch_id="rp-special-order",
            k=6,
            candidate_extra_deltas=[SPECIAL_REGRESSION_DELTA],
        )
        report = out["gate_report"]
        self.assertEqual(report["decision"], DECISION_KEEP_INCUMBENT)
        self.assertEqual(report["gate_status"], GATE_BLOCKED_REGRESSION)
        verdict = report["special_verdicts"][0]
        self.assertEqual(verdict["verdict"], VERDICT_REGRESSED)
        self.assertIn("Q-SPECIAL-ORDER", report["blocking_query_ids"])
        # 非空榜退化：两版都有候选，只是排序变差
        self.assertGreater(verdict["candidate_pool_size"], 0)
        self.assertGreater(verdict["incumbent_pool_size"], 0)
        self.assertGreater(verdict["incumbent_mrr"], verdict["candidate_mrr"])

    def test_old_finds_signed_berth_new_empty_pool_is_hard_regression(self) -> None:
        disp = self._new_dispatcher()
        out = disp.run_release_replay(
            work_orders=[SPECIAL_EMPTY_ORDER],
            candidate_policy=self._policy(),
            candidate_generation_id="gen-cand",
            replay_batch_id="rp-empty",
            k=6,
            candidate_typhoon_notices=[EMPTY_POOL_NOTICE],
        )
        report = out["gate_report"]
        verdict = report["special_verdicts"][0]
        self.assertEqual(verdict["verdict"], VERDICT_EMPTY_POOL_REGRESSION)
        self.assertGreater(verdict["incumbent_pool_size"], 0)
        self.assertEqual(verdict["candidate_pool_size"], 0)
        self.assertEqual(report["decision"], DECISION_KEEP_INCUMBENT)
        self.assertEqual(report["gate_status"], GATE_BLOCKED_REGRESSION)
        self.assertIn("Q-SPECIAL-EMPTY", report["blocking_query_ids"])

    def test_unlabeled_order_excluded_from_win_loss(self) -> None:
        disp = self._new_dispatcher()
        out = disp.run_release_replay(
            work_orders=[UNLABELED_ORDER],
            candidate_policy=self._policy(**IMPROVEMENT_POLICY_OVERRIDE),
            candidate_generation_id="gen-cand",
            replay_batch_id="rp-unlabeled",
            k=6,
            candidate_extra_deltas=[IMPROVING_DELTA],
        )
        report = out["gate_report"]
        self.assertEqual(report["counted_orders"], 0)
        self.assertEqual(report["excluded_no_label_orders"], 1)
        self.assertEqual(report["regular_verdicts"][0]["verdict"], VERDICT_EXCLUDED_NO_LABELS)
        # 无任何带核签问单 -> 拒绝换版
        self.assertEqual(report["decision"], DECISION_KEEP_INCUMBENT)
        self.assertEqual(report["gate_status"], GATE_BLOCKED_NO_LABELED_ORDERS)

    def test_both_empty_pool_order_excluded_not_counted(self) -> None:
        gate = ReleaseReplayGate(default_k=6)
        order = ReplayWorkOrder("Q-BOTH-EMPTY", {}, {"SLOT-X": 2})
        from drydock_bay_index.release_replay_gate.contracts import ArmReplayOutcome

        inc = ArmReplayOutcome("incumbent", "g1", "h1", (), 0, 0.0, 0.0, 0.0, "EMPTY_POOL")
        cand = ArmReplayOutcome("candidate", "g2", "h2", (), 0, 0.0, 0.0, 0.0, "EMPTY_POOL")
        verdict = gate.compare_order(order, inc, cand)
        self.assertEqual(verdict.verdict, VERDICT_EXCLUDED_BOTH_EMPTY)
        self.assertFalse(verdict.counted_in_decision)

    def test_identical_metrics_are_tie_not_regression(self) -> None:
        gate = ReleaseReplayGate(default_k=6)
        order = ReplayWorkOrder("Q-TIE", {}, {"S1": 2, "S2": 1})
        from drydock_bay_index.release_replay_gate.contracts import ArmReplayOutcome

        inc = ArmReplayOutcome("incumbent", "g1", "h1", ("S1", "S2"), 2, 1.0, 1.0, 1.0, "OK")
        cand = ArmReplayOutcome("candidate", "g2", "h2", ("S1", "S2"), 2, 1.0, 1.0, 1.0, "OK")
        verdict = gate.compare_order(order, inc, cand)
        self.assertEqual(verdict.verdict, VERDICT_TIE)
        self.assertTrue(verdict.counted_in_decision)

    def test_all_tie_batch_keeps_incumbent_even_through_gate_ok(self) -> None:
        disp = self._new_dispatcher()
        tie_order = {
            "query_id": "Q-TIE-LIVE",
            "batch_kind": BATCH_REGULAR,
            "relevance": {"SLOT-2A-W49": 3, "SLOT-3A-W49": 2},
            "vessel_query": {
                "vessel_length_m": 250.0,
                "vessel_beam_m": 40.0,
                "draft_m": 11.0,
                "keel_load_tpm": 150.0,
                "required_crane_t": 200.0,
                "required_shore_kv": 6.6,
                "coating_humidity_limit": 72.0,
                "tugs_needed": 3,
                "desired_start_ts": 1765260000,
                "desired_end_ts": 1765400000,
                "work_tags": ["hull_blasting", "keel_plate"],
                "top_k": 6,
            },
        }
        out = disp.run_release_replay(
            work_orders=[tie_order],
            candidate_policy=self._policy(),
            candidate_generation_id="gen-cand",
            replay_batch_id="rp-tie",
            k=6,
        )
        report = out["gate_report"]
        self.assertEqual(report["regular_verdicts"][0]["verdict"], VERDICT_TIE)
        self.assertEqual(report["decision"], DECISION_KEEP_INCUMBENT)
        self.assertEqual(report["gate_status"], GATE_OK)


class TestReleaseReplayGateDecision(_DispatcherHarness):
    def test_combined_batch_improvement_plus_special_regression_keeps_incumbent(self) -> None:
        disp = self._new_dispatcher()
        # 待发策略调整 rrf_k；新增常规泊位带来召回改善，新增特种高匹配泊位导致排序退化
        policy = self._policy(rrf_k=45.0)
        out = disp.run_release_replay(
            work_orders=[
                REGULAR_RECALL_ORDER,
                UNLABELED_ORDER,
                SPECIAL_ORDER_REGRESSION_ORDER,
                SPECIAL_EMPTY_ORDER,
            ],
            candidate_policy=policy,
            candidate_generation_id="gen-20261207-0003",
            replay_batch_id="replay-w50-gate-0001",
            k=6,
            candidate_extra_deltas=[IMPROVING_DELTA, SPECIAL_REGRESSION_DELTA],
            candidate_typhoon_notices=[EMPTY_POOL_NOTICE],
        )
        report = out["gate_report"]
        self.assertEqual(report["total_orders"], 4)
        self.assertEqual(report["counted_orders"], 3)
        self.assertEqual(report["excluded_no_label_orders"], 1)
        self.assertEqual(report["regular_summary"]["improved"], 1)
        self.assertEqual(report["special_summary"]["regressed"], 1)
        self.assertEqual(report["special_summary"]["empty_pool_regressed"], 1)
        # 即便常规召回改善，特种修船退化仍阻断换版
        self.assertEqual(report["decision"], DECISION_KEEP_INCUMBENT)
        self.assertEqual(report["gate_status"], GATE_BLOCKED_REGRESSION)
        self.assertEqual(
            set(report["blocking_query_ids"]),
            {"Q-SPECIAL-ORDER", "Q-SPECIAL-EMPTY"},
        )

    def test_fingerprint_binds_generation_config_version_and_orders(self) -> None:
        disp = self._new_dispatcher()
        orders = [REGULAR_RECALL_ORDER]
        arms_a = disp.build_replay_arms(
            candidate_policy=self._policy(rrf_k=45.0),
            candidate_generation_id="gen-cand",
            candidate_extra_deltas=[IMPROVING_DELTA],
        )
        report_a = disp.replay_gate.run_replay_gate(
            work_orders=[ReplayWorkOrder.from_dict(REGULAR_RECALL_ORDER, 1)],
            incumbent_arm=arms_a["incumbent_arm"],
            candidate_arm=arms_a["candidate_arm"],
            replay_batch_id="rp-fp",
            k=6,
        )
        # 换一个待发世代号 -> 指纹必须变化
        arms_b = disp.build_replay_arms(
            candidate_policy=self._policy(rrf_k=45.0),
            candidate_generation_id="gen-cand-renamed",
            candidate_extra_deltas=[IMPROVING_DELTA],
        )
        report_b = disp.replay_gate.run_replay_gate(
            work_orders=[ReplayWorkOrder.from_dict(REGULAR_RECALL_ORDER, 1)],
            incumbent_arm=arms_b["incumbent_arm"],
            candidate_arm=arms_b["candidate_arm"],
            replay_batch_id="rp-fp",
            k=6,
        )
        self.assertNotEqual(report_a.replay_fingerprint, report_b.replay_fingerprint)

    def test_stale_replay_rejected_after_candidate_config_changes(self) -> None:
        disp = self._new_dispatcher()
        orders = [ReplayWorkOrder.from_dict(REGULAR_RECALL_ORDER, 1)]
        arms = disp.build_replay_arms(
            candidate_policy=self._policy(rrf_k=45.0),
            candidate_generation_id="gen-cand",
            candidate_extra_deltas=[IMPROVING_DELTA],
        )
        report = disp.replay_gate.run_replay_gate(
            work_orders=orders,
            incumbent_arm=arms["incumbent_arm"],
            candidate_arm=arms["candidate_arm"],
            replay_batch_id="rp-stale",
            k=6,
        )
        # 待发索引更新后 config_hash 旋转 -> 旧回放必须判为陈旧
        ok, message = disp.replay_gate.validate_report_freshness(
            report=report,
            incumbent_config_hash=report.incumbent_config_hash,
            candidate_config_hash="rotated-hash-after-index-update",
            incumbent_generation_id=report.incumbent_generation_id,
            candidate_generation_id=report.candidate_generation_id,
            incumbent_version=report.incumbent_version,
            candidate_version=report.candidate_version + 1,
            replay_batch_id="rp-stale",
            work_orders=orders,
            top_k=6,
        )
        self.assertFalse(ok)
        self.assertTrue(message.startswith(GATE_STALE_REPLAY))

    def test_tampered_relevance_labels_invalidate_fingerprint(self) -> None:
        disp = self._new_dispatcher()
        arms = disp.build_replay_arms(
            candidate_policy=self._policy(rrf_k=45.0),
            candidate_generation_id="gen-cand",
            candidate_extra_deltas=[IMPROVING_DELTA],
        )
        original = ReplayWorkOrder.from_dict(REGULAR_RECALL_ORDER, 1)
        report = disp.replay_gate.run_replay_gate(
            work_orders=[original],
            incumbent_arm=arms["incumbent_arm"],
            candidate_arm=arms["candidate_arm"],
            replay_batch_id="rp-tamper",
            k=6,
        )
        tampered = ReplayWorkOrder.from_dict(
            {**REGULAR_RECALL_ORDER, "relevance": {"SLOT-2A-W49": 5}}, 2
        )
        ok, message = disp.replay_gate.validate_report_freshness(
            report=report,
            incumbent_config_hash=report.incumbent_config_hash,
            candidate_config_hash=report.candidate_config_hash,
            incumbent_generation_id=report.incumbent_generation_id,
            candidate_generation_id=report.candidate_generation_id,
            incumbent_version=report.incumbent_version,
            candidate_version=report.candidate_version,
            replay_batch_id="rp-tamper",
            work_orders=[tampered],
            top_k=6,
        )
        self.assertFalse(ok)
        self.assertIn("fingerprint mismatch", message)


class TestGatedPublishReceipt(_DispatcherHarness):
    def test_promotion_switches_version_and_writes_basis_receipt(self) -> None:
        disp = self._new_dispatcher()
        ptr_before = disp.gen_controller.current_pointer()
        out = disp.publish_with_replay_gate(
            work_orders=[REGULAR_RECALL_ORDER],
            candidate_policy=self._policy(**IMPROVEMENT_POLICY_OVERRIDE),
            candidate_generation_id="gen-20261207-0003",
            replay_batch_id="rp-publish-ok",
            k=6,
            candidate_extra_deltas=[IMPROVING_DELTA],
        )
        receipt = out["receipt"]
        self.assertTrue(receipt["ok"])
        self.assertEqual(receipt["status_code"], RECEIPT_PUBLISHED)
        # 实际启用版本写清
        self.assertEqual(receipt["activated_generation_id"], "gen-20261207-0003")
        self.assertEqual(receipt["activated_version"], ptr_before["version"] + 1)
        self.assertEqual(receipt["decision"], DECISION_PROMOTE_CANDIDATE)
        # 依据：回放批次与新鲜指纹
        self.assertEqual(receipt["replay_batch_id"], "rp-publish-ok")
        self.assertEqual(len(receipt["replay_fingerprint"]), 64)
        # 落地前指纹已失效、落地后重新回放生成新指纹
        self.assertNotEqual(
            out["stale_pre_staging_report_fingerprint"], receipt["replay_fingerprint"]
        )
        self.assertIn(GATE_STALE_REPLAY, out["stale_reason"])
        # 活系统指针确实切换
        self.assertEqual(
            disp.gen_controller.current_pointer()["active_gen_id"], "gen-20261207-0003"
        )
        # 审计链包含 REPLAY_GATE 凭证且哈希链完整
        summary = disp.audit_store.ledger_summary()
        self.assertTrue(summary["chain_verified"])
        actions = [v.action for v in disp.audit_store.snapshot().vouchers]
        self.assertIn("REPLAY_GATE", actions)

    def test_blocking_regression_keeps_incumbent_and_does_not_touch_index(self) -> None:
        disp = self._new_dispatcher()
        ptr_before = disp.gen_controller.current_pointer()
        policy_hash_before = ptr_before["config_hash"]
        out = disp.publish_with_replay_gate(
            work_orders=[SPECIAL_ORDER_REGRESSION_ORDER, SPECIAL_EMPTY_ORDER],
            candidate_policy=self._policy(),
            candidate_generation_id="gen-20261207-0003",
            replay_batch_id="rp-publish-block",
            k=6,
            candidate_extra_deltas=[SPECIAL_REGRESSION_DELTA],
            candidate_typhoon_notices=[EMPTY_POOL_NOTICE],
        )
        receipt = out["receipt"]
        self.assertTrue(receipt["ok"])
        self.assertEqual(receipt["decision"], DECISION_KEEP_INCUMBENT)
        self.assertEqual(receipt["activated_generation_id"], ptr_before["active_gen_id"])
        # 版本与配置指纹均未变，待发索引未落地
        ptr_after = disp.gen_controller.current_pointer()
        self.assertEqual(ptr_after["version"], ptr_before["version"])
        self.assertEqual(ptr_after["config_hash"], policy_hash_before)
        self.assertIsNone(out["staging"])
        self.assertEqual(
            set(out["gate_report"]["blocking_query_ids"]),
            {"Q-SPECIAL-ORDER", "Q-SPECIAL-EMPTY"},
        )

    def test_stale_replay_cannot_be_used_to_switch(self) -> None:
        disp = self._new_dispatcher()
        orders = [ReplayWorkOrder.from_dict(REGULAR_RECALL_ORDER, 1)]
        arms = disp.build_replay_arms(
            candidate_policy=self._policy(**IMPROVEMENT_POLICY_OVERRIDE),
            candidate_generation_id="gen-20261207-0003",
            candidate_extra_deltas=[IMPROVING_DELTA],
        )
        # 先产出一份回放报告（绑定当时两版状态）
        report = disp.replay_gate.run_replay_gate(
            work_orders=orders,
            incumbent_arm=arms["incumbent_arm"],
            candidate_arm=arms["candidate_arm"],
            replay_batch_id="rp-manual",
            k=6,
        )
        # 待发索引在回放后被更新（指纹旋转），拿旧报告去校验 -> 拒绝据此换版
        ok, message = disp.replay_gate.validate_report_freshness(
            report=report,
            incumbent_config_hash=report.incumbent_config_hash,
            candidate_config_hash="post-update-hash",
            incumbent_generation_id=report.incumbent_generation_id,
            candidate_generation_id=report.candidate_generation_id,
            incumbent_version=report.incumbent_version,
            candidate_version=report.candidate_version + 1,
            replay_batch_id="rp-manual",
            work_orders=orders,
            top_k=6,
        )
        self.assertFalse(ok)
        self.assertTrue(message.startswith(GATE_STALE_REPLAY))


class TestSampleReplayFileContract(_DispatcherHarness):
    def test_sample_work_orders_reproduce_documented_gate_decision(self) -> None:
        disp = self._new_dispatcher()
        doc = _load_json("release_replay_work_orders.json")
        policy = self._policy(**doc["candidate_policy_overrides"])
        out = disp.run_release_replay(
            work_orders=doc["work_orders"],
            candidate_policy=policy,
            candidate_generation_id=doc["candidate_generation_id"],
            replay_batch_id=doc["replay_batch_id"],
            k=int(doc["k"]),
            candidate_extra_deltas=doc["candidate_extra_deltas"],
            candidate_typhoon_notices=doc["candidate_typhoon_notices"],
        )
        report = out["gate_report"]
        self.assertEqual(report["decision"], DECISION_KEEP_INCUMBENT)
        self.assertEqual(report["gate_status"], GATE_BLOCKED_REGRESSION)
        self.assertEqual(report["counted_orders"], 3)
        self.assertEqual(report["excluded_no_label_orders"], 1)
        self.assertEqual(
            set(report["blocking_query_ids"]),
            {"Q-SPECIAL-ORDER", "Q-SPECIAL-EMPTY"},
        )
        verdicts = {v["query_id"]: v["verdict"] for v in
                    report["regular_verdicts"] + report["special_verdicts"]}
        self.assertEqual(verdicts["Q-REG-RECALL"], VERDICT_IMPROVED)
        self.assertEqual(verdicts["Q-REG-UNLABELED"], VERDICT_EXCLUDED_NO_LABELS)
        self.assertEqual(verdicts["Q-SPECIAL-ORDER"], VERDICT_REGRESSED)
        self.assertEqual(verdicts["Q-SPECIAL-EMPTY"], VERDICT_EMPTY_POOL_REGRESSION)


if __name__ == "__main__":
    unittest.main()
