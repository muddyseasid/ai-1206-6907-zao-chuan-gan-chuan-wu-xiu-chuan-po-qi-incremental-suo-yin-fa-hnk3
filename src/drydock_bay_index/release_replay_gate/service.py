from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from drydock_bay_index.berth_slot_retriever import BerthSlotRetriever, VesselQuerySpec
from drydock_bay_index.dock_delta_ingestor import DockDeltaIngestor
from drydock_bay_index.dock_eval_harness import (
    DockEvalHarness,
    EvalQueryCase,
)
from drydock_bay_index.dock_gen_controller import compute_config_hash
from drydock_bay_index.dock_yield_ranker import DockYieldRanker
from drydock_bay_index.keel_block_inv_idx import BaySpec, KeelBlockInvertedIndex
from drydock_bay_index.typhoon_delay_revoker import TyphoonDelayRevoker

from .contracts import (
    BATCH_SPECIAL,
    DECISION_KEEP_INCUMBENT,
    DECISION_PROMOTE_CANDIDATE,
    GATE_BLOCKED_NO_LABELED_ORDERS,
    GATE_BLOCKED_REGRESSION,
    GATE_OK,
    GATE_STALE_REPLAY,
    VERDICT_EMPTY_POOL_REGRESSION,
    VERDICT_EXCLUDED_BOTH_EMPTY,
    VERDICT_EXCLUDED_NO_LABELS,
    VERDICT_IMPROVED,
    VERDICT_REGRESSED,
    VERDICT_TIE,
    ArmReplayOutcome,
    ReplayGateReport,
    ReplayOrderVerdict,
    ReplayWorkOrder,
)

ARM_INCUMBENT = "incumbent"
ARM_CANDIDATE = "candidate"


class ReplayArm:
    """完全隔离的单版本回放臂：独立建索引/召回/精排，不触碰在用活系统。"""

    def __init__(
        self,
        arm: str,
        generation_id: str,
        policy: Mapping[str, Any],
        seed_bays: Sequence[Mapping[str, Any]],
        ingestor: DockDeltaIngestor,
        index: KeelBlockInvertedIndex,
        revoker: TyphoonDelayRevoker,
        retriever: BerthSlotRetriever,
        ranker: DockYieldRanker,
        config_hash: str,
        version: int,
    ) -> None:
        self.arm = arm
        self.generation_id = generation_id
        self.policy = dict(policy)
        self.seed_bays = [dict(b) for b in seed_bays]
        self.ingestor = ingestor
        self.index = index
        self.revoker = revoker
        self.retriever = retriever
        self.ranker = ranker
        self.config_hash = config_hash
        self.version = int(version)


class ReleaseReplayGate:
    """泊期索引发布前的两版同单回放门禁：同批修船问单回放在用版与待发版并据此换版。"""

    def __init__(self, default_k: int = 5) -> None:
        if default_k <= 0:
            raise ValueError(f"default_k must be positive, got {default_k}")
        self.default_k = int(default_k)
        self.evaluator = DockEvalHarness(default_k=self.default_k)

    # ------------------------------------------------------------------ #
    # 隔离回放臂构建
    # ------------------------------------------------------------------ #
    def build_isolated_arm(
        self,
        arm: str,
        generation_id: str,
        policy: Mapping[str, Any],
        seed_bays: Sequence[Mapping[str, Any]],
        raw_deltas: Sequence[dict[str, Any]],
        alias_links: Sequence[Sequence[str]] = (),
        typhoon_notices: Sequence[dict[str, Any]] = (),
        segment_id: str = "seg-replay",
        version: int = 1,
    ) -> ReplayArm:
        """用同一批原始输入在全新组件实例上确定性重建一个版本臂。"""
        policy = dict(policy)
        bay_specs = [BaySpec.from_dict(b) for b in seed_bays]
        cfg_hash = compute_config_hash(policy, seed_bays)

        ingestor = DockDeltaIngestor(
            max_vessel_draft_m=float(policy.get("max_vessel_draft_m", 24.0)),
            max_keel_load_tpm=float(policy.get("max_keel_load_ton_per_m", 280.0)),
        )
        ingestor.ingest_batch(
            raw_deltas=raw_deltas,
            alias_links=alias_links,
            stream_batch_id=f"replay-{arm}",
        )

        index = KeelBlockInvertedIndex(
            bay_specs=bay_specs,
            draft_buckets_m=policy.get("draft_buckets_m", [6.0, 9.5, 13.0, 17.5, 22.0]),
            config_hash=cfg_hash,
        )
        index.build_segment(ingestor.active_records(), segment_id=segment_id, generation_id=generation_id)
        index.merge_segments(generation_id=generation_id)

        revoker = TyphoonDelayRevoker()
        if typhoon_notices:
            revoker.apply_revocation_batch(notices=typhoon_notices, batch_id=f"replay-{arm}-rev")

        weights = policy.get("route_weights", {})
        retriever = BerthSlotRetriever(
            index=index,
            revoker=revoker,
            rrf_k=float(policy.get("rrf_k", 60.0)),
            w_rule=float(weights.get("rule_inv_idx", 0.62)),
            w_condition=float(weights.get("condition_match", 0.38)),
            min_propensity=float(policy.get("ips_min_propensity", 0.15)),
            config_hash=cfg_hash,
        )
        ranker = DockYieldRanker(
            temperature=float(policy.get("softmax_temperature", 1.25)),
            typhoon_risk_penalty=float(policy.get("typhoon_risk_penalty", 0.35)),
        )
        return ReplayArm(
            arm=arm,
            generation_id=generation_id,
            policy=policy,
            seed_bays=list(seed_bays),
            ingestor=ingestor,
            index=index,
            revoker=revoker,
            retriever=retriever,
            ranker=ranker,
            config_hash=cfg_hash,
            version=version,
        )

    # ------------------------------------------------------------------ #
    # 单臂单问回放
    # ------------------------------------------------------------------ #
    def replay_arm_query(self, arm: ReplayArm, order: ReplayWorkOrder, k: int | None = None) -> ArmReplayOutcome:
        top_k = self.default_k if k is None else int(k)
        spec = VesselQuerySpec(
            query_id=order.query_id,
            vessel_length_m=float(order.vessel_query.get("vessel_length_m", 280.0)),
            vessel_beam_m=float(order.vessel_query.get("vessel_beam_m", 44.0)),
            draft_m=float(order.vessel_query.get("draft_m", 11.5)),
            keel_load_tpm=float(order.vessel_query.get("keel_load_tpm", 150.0)),
            required_crane_t=float(order.vessel_query.get("required_crane_t", 200.0)),
            required_shore_kv=float(order.vessel_query.get("required_shore_kv", 6.6)),
            coating_humidity_limit=float(order.vessel_query.get("coating_humidity_limit", 72.0)),
            tugs_needed=int(order.vessel_query.get("tugs_needed", 3)),
            desired_start_ts=int(order.vessel_query.get("desired_start_ts", 1765000000)),
            desired_end_ts=int(order.vessel_query.get("desired_end_ts", 1765300000)),
            work_tags=tuple(str(t) for t in order.vessel_query.get("work_tags", [])),
            top_k=int(order.vessel_query.get("top_k", top_k)),
        )
        recall = arm.retriever.retrieve(spec)
        rank_report = arm.ranker.rank_candidates(spec.query_id, recall.candidates)
        ranked_ids = tuple(c.slot_id for c in rank_report.ranked_candidates)

        metric = self.evaluator.evaluate_query(
            EvalQueryCase(query_id=order.query_id, ranked_slot_ids=ranked_ids, relevance=dict(order.relevance)),
            k=top_k,
        )
        return ArmReplayOutcome(
            arm=arm.arm,
            generation_id=arm.generation_id,
            config_hash=arm.config_hash,
            ranked_slot_ids=ranked_ids,
            pool_size=metric.pool_size,
            reciprocal_rank=metric.reciprocal_rank,
            ndcg_at_k=metric.ndcg_at_k,
            recall_at_k=metric.recall_at_k,
            metric_status=metric.status_code,
        )

    # ------------------------------------------------------------------ #
    # 同问跨版判定
    # ------------------------------------------------------------------ #
    def compare_order(
        self,
        order: ReplayWorkOrder,
        incumbent: ArmReplayOutcome,
        candidate: ArmReplayOutcome,
    ) -> ReplayOrderVerdict:
        base = dict(
            query_id=order.query_id,
            batch_kind=order.batch_kind,
            incumbent_mrr=incumbent.reciprocal_rank,
            candidate_mrr=candidate.reciprocal_rank,
            incumbent_ndcg=incumbent.ndcg_at_k,
            candidate_ndcg=candidate.ndcg_at_k,
            incumbent_recall=incumbent.recall_at_k,
            candidate_recall=candidate.recall_at_k,
            incumbent_pool_size=incumbent.pool_size,
            candidate_pool_size=candidate.pool_size,
            signed_label_count=len(order.relevance),
            incumbent_outcome=incumbent,
            candidate_outcome=candidate,
        )

        # 缺少核签标注的问单不计入两版胜负
        if not order.has_signed_labels or not order.relevance:
            return ReplayOrderVerdict(
                **base,
                verdict=VERDICT_EXCLUDED_NO_LABELS,
                counted_in_decision=False,
                detail="missing signed relevance labels; excluded from version win/loss",
            )

        # 旧版能搜到核签泊位而新版空榜，必须算退化（硬规则优先于指标比较）
        if candidate.pool_size == 0 and incumbent.pool_size > 0:
            return ReplayOrderVerdict(
                **base,
                verdict=VERDICT_EMPTY_POOL_REGRESSION,
                counted_in_decision=True,
                detail="candidate returns empty pool while incumbent still surfaces signed berths",
            )

        # 两版均空榜：无可比排序信号，不计入胜负（保留诊断）
        if candidate.pool_size == 0 and incumbent.pool_size == 0:
            return ReplayOrderVerdict(
                **base,
                verdict=VERDICT_EXCLUDED_BOTH_EMPTY,
                counted_in_decision=False,
                detail="both arms return empty pools; no comparable ranking signal",
            )

        # 排序退化按 MRR -> NDCG -> Recall 的确定性次序比较
        inc_triple = (incumbent.reciprocal_rank, incumbent.ndcg_at_k, incumbent.recall_at_k)
        cand_triple = (candidate.reciprocal_rank, candidate.ndcg_at_k, candidate.recall_at_k)
        if cand_triple > inc_triple:
            verdict, detail = VERDICT_IMPROVED, "candidate ranking metrics improve over incumbent"
        elif cand_triple < inc_triple:
            verdict, detail = VERDICT_REGRESSED, "candidate ranking metrics regress versus incumbent"
        else:
            verdict, detail = VERDICT_TIE, "identical MRR/NDCG/Recall across both arms"
        return ReplayOrderVerdict(**base, verdict=verdict, counted_in_decision=True, detail=detail)

    # ------------------------------------------------------------------ #
    # 整批回放门禁
    # ------------------------------------------------------------------ #
    def run_replay_gate(
        self,
        work_orders: Sequence[ReplayWorkOrder | dict[str, Any]],
        incumbent_arm: ReplayArm,
        candidate_arm: ReplayArm,
        replay_batch_id: str = "replay-batch",
        k: int | None = None,
    ) -> ReplayGateReport:
        top_k = self.default_k if k is None else int(k)
        orders: list[ReplayWorkOrder] = []
        for idx, item in enumerate(work_orders, 1):
            orders.append(item if isinstance(item, ReplayWorkOrder) else ReplayWorkOrder.from_dict(item, idx))

        report = ReplayGateReport(
            replay_batch_id=replay_batch_id,
            top_k=top_k,
            incumbent_generation_id=incumbent_arm.generation_id,
            candidate_generation_id=candidate_arm.generation_id,
            incumbent_config_hash=incumbent_arm.config_hash,
            candidate_config_hash=candidate_arm.config_hash,
            incumbent_version=incumbent_arm.version,
            candidate_version=candidate_arm.version,
            total_orders=len(orders),
            counted_orders=0,
            excluded_no_label_orders=0,
            excluded_both_empty_orders=0,
        )

        counted: list[ReplayOrderVerdict] = []
        for order in orders:
            inc_out = self.replay_arm_query(incumbent_arm, order, k=top_k)
            cand_out = self.replay_arm_query(candidate_arm, order, k=top_k)
            verdict = self.compare_order(order, inc_out, cand_out)

            if verdict.verdict == VERDICT_EXCLUDED_NO_LABELS:
                report.excluded_no_label_orders += 1
            elif verdict.verdict == VERDICT_EXCLUDED_BOTH_EMPTY:
                report.excluded_both_empty_orders += 1
            else:
                counted.append(verdict)
                report.counted_orders += 1

            if order.batch_kind == BATCH_SPECIAL:
                report.special_verdicts.append(verdict)
            else:
                report.regular_verdicts.append(verdict)

        self._tally(report.regular_verdicts, report, "regular")
        self._tally(report.special_verdicts, report, "special")

        if counted:
            n = float(len(counted))
            report.aggregate_incumbent_mrr = sum(v.incumbent_mrr for v in counted) / n
            report.aggregate_candidate_mrr = sum(v.candidate_mrr for v in counted) / n
            report.aggregate_incumbent_ndcg = sum(v.incumbent_ndcg for v in counted) / n
            report.aggregate_candidate_ndcg = sum(v.candidate_ndcg for v in counted) / n

        self._decide(report)
        report.replay_fingerprint = self.compute_replay_fingerprint(
            replay_batch_id=replay_batch_id,
            incumbent_arm=incumbent_arm,
            candidate_arm=candidate_arm,
            work_orders=orders,
            top_k=top_k,
        )
        return report

    @staticmethod
    def _tally(verdicts: Sequence[ReplayOrderVerdict], report: ReplayGateReport, kind: str) -> None:
        prefix = "special" if kind == "special" else "regular"
        for v in verdicts:
            if not v.counted_in_decision:
                continue
            if v.verdict == VERDICT_IMPROVED:
                setattr(report, f"{prefix}_improved", getattr(report, f"{prefix}_improved") + 1)
            elif v.verdict == VERDICT_REGRESSED:
                setattr(report, f"{prefix}_regressed", getattr(report, f"{prefix}_regressed") + 1)
            elif v.verdict == VERDICT_EMPTY_POOL_REGRESSION:
                setattr(
                    report,
                    f"{prefix}_empty_pool_regressed",
                    getattr(report, f"{prefix}_empty_pool_regressed") + 1,
                )
            elif v.verdict == VERDICT_TIE:
                setattr(report, f"{prefix}_ties", getattr(report, f"{prefix}_ties") + 1)

    def _decide(self, report: ReplayGateReport) -> None:
        if report.counted_orders == 0:
            report.decision = DECISION_KEEP_INCUMBENT
            report.gate_status = GATE_BLOCKED_NO_LABELED_ORDERS
            report.decision_reason = (
                "no signed-label work order survived filtering; refuse to switch versions without comparable evidence"
            )
            return

        regressions = [
            v
            for v in (report.regular_verdicts + report.special_verdicts)
            if v.counted_in_decision
            and v.verdict in (VERDICT_REGRESSED, VERDICT_EMPTY_POOL_REGRESSION)
        ]
        report.blocking_query_ids = sorted(v.query_id for v in regressions)

        if regressions:
            report.decision = DECISION_KEEP_INCUMBENT
            report.gate_status = GATE_BLOCKED_REGRESSION
            empty_hits = [v.query_id for v in regressions if v.verdict == VERDICT_EMPTY_POOL_REGRESSION]
            special_hits = [v.query_id for v in regressions if v.batch_kind == BATCH_SPECIAL]
            reasons = []
            if empty_hits:
                reasons.append(f"empty-pool regression on signed berths: {empty_hits}")
            if special_hits:
                reasons.append(f"special-repair ranking regression risks berth scheduling: {special_hits}")
            other = [
                v.query_id
                for v in regressions
                if v.verdict == VERDICT_REGRESSED and v.batch_kind != BATCH_SPECIAL
            ]
            if other:
                reasons.append(f"regular ranking regression: {other}")
            report.decision_reason = "; ".join(reasons)
            return

        total_improved = report.regular_improved + report.special_improved
        if total_improved == 0:
            report.decision = DECISION_KEEP_INCUMBENT
            report.gate_status = GATE_OK
            report.decision_reason = "no regression but also no measurable improvement; incumbent retained by default"
            return

        report.decision = DECISION_PROMOTE_CANDIDATE
        report.gate_status = GATE_OK
        report.decision_reason = (
            f"candidate improves {total_improved} signed-label order(s) with zero regression; safe to switch version"
        )

    # ------------------------------------------------------------------ #
    # 指纹与新鲜度
    # ------------------------------------------------------------------ #
    @staticmethod
    def compute_replay_fingerprint(
        replay_batch_id: str,
        incumbent_arm: ReplayArm,
        candidate_arm: ReplayArm,
        work_orders: Sequence[ReplayWorkOrder],
        top_k: int,
    ) -> str:
        """将回放结论绑定到问单批次、两版世代/配置指纹/版本号与 K，任一变化即失效。"""
        payload = {
            "replay_batch_id": replay_batch_id,
            "top_k": top_k,
            "incumbent": {
                "generation_id": incumbent_arm.generation_id,
                "config_hash": incumbent_arm.config_hash,
                "version": incumbent_arm.version,
            },
            "candidate": {
                "generation_id": candidate_arm.generation_id,
                "config_hash": candidate_arm.config_hash,
                "version": candidate_arm.version,
            },
            "orders": [
                {
                    "query_id": o.query_id,
                    "batch_kind": o.batch_kind,
                    "has_signed_labels": o.has_signed_labels,
                    "relevance": dict(sorted(o.relevance.items())),
                    "vessel_query": o.vessel_query,
                }
                for o in sorted(work_orders, key=lambda o: o.query_id)
            ],
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def validate_report_freshness(
        self,
        report: ReplayGateReport,
        incumbent_config_hash: str,
        candidate_config_hash: str,
        incumbent_generation_id: str,
        candidate_generation_id: str,
        incumbent_version: int,
        candidate_version: int,
        replay_batch_id: str,
        work_orders: Sequence[ReplayWorkOrder],
        top_k: int,
    ) -> tuple[bool, str]:
        """待发索引更新后旧回放结果必须失效：任一绑定字段漂移即拒绝据此换版。"""
        checks = [
            (report.incumbent_config_hash, incumbent_config_hash, "incumbent config_hash"),
            (report.candidate_config_hash, candidate_config_hash, "candidate config_hash"),
            (report.incumbent_generation_id, incumbent_generation_id, "incumbent generation_id"),
            (report.candidate_generation_id, candidate_generation_id, "candidate generation_id"),
            (report.incumbent_version, int(incumbent_version), "incumbent version"),
            (report.candidate_version, int(candidate_version), "candidate version"),
            (report.replay_batch_id, replay_batch_id, "replay batch id"),
            (report.top_k, int(top_k), "eval top_k"),
        ]
        for actual, expected, label in checks:
            if actual != expected:
                return False, f"{GATE_STALE_REPLAY}: {label} drifted (report={actual!r}, current={expected!r})"

        # 重新计算指纹，捕获问单内容/相关性标注被替换的情形
        class _ArmRef:
            def __init__(self, generation_id: str, config_hash: str, version: int) -> None:
                self.generation_id = generation_id
                self.config_hash = config_hash
                self.version = version

        incumbent_ref = _ArmRef(incumbent_generation_id, incumbent_config_hash, incumbent_version)
        candidate_ref = _ArmRef(candidate_generation_id, candidate_config_hash, candidate_version)
        recomputed = self.compute_replay_fingerprint(
            replay_batch_id=replay_batch_id,
            incumbent_arm=incumbent_ref,  # type: ignore[arg-type]
            candidate_arm=candidate_ref,  # type: ignore[arg-type]
            work_orders=work_orders,
            top_k=top_k,
        )
        if recomputed != report.replay_fingerprint:
            return False, (
                f"{GATE_STALE_REPLAY}: replay fingerprint mismatch "
                "(work-order content or relevance labels changed since replay)"
            )
        return True, GATE_OK
