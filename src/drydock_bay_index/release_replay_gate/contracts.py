from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

# 单问单回放判定类别
VERDICT_IMPROVED = "IMPROVED"
VERDICT_REGRESSED = "REGRESSED"
VERDICT_EMPTY_POOL_REGRESSION = "EMPTY_POOL_REGRESSION"
VERDICT_TIE = "TIE"
VERDICT_EXCLUDED_NO_LABELS = "EXCLUDED_NO_LABELS"
VERDICT_EXCLUDED_BOTH_EMPTY = "EXCLUDED_BOTH_EMPTY"

# 换版决策
DECISION_PROMOTE_CANDIDATE = "PROMOTE_CANDIDATE"
DECISION_KEEP_INCUMBENT = "KEEP_INCUMBENT"

# 门禁状态码
GATE_OK = "GATE_OK"
GATE_BLOCKED_REGRESSION = "GATE_BLOCKED_REGRESSION"
GATE_BLOCKED_NO_LABELED_ORDERS = "GATE_BLOCKED_NO_LABELED_ORDERS"
GATE_STALE_REPLAY = "STALE_REPLAY_RESULT"

# 发布回执状态码
RECEIPT_PUBLISHED = "REPLAY_GATE_PUBLISHED"
RECEIPT_REJECTED_STALE = "REPLAY_GATE_REJECTED_STALE"
RECEIPT_REJECTED_LOCK = "REPLAY_GATE_REJECTED_LOCK"

# 问单批次
BATCH_REGULAR = "regular"
BATCH_SPECIAL = "special"
VALID_BATCH_KINDS = frozenset({BATCH_REGULAR, BATCH_SPECIAL})


def normalize_relevance(raw: Mapping[str, Any] | None) -> dict[str, int]:
    """归一核签标注：仅保留正相关（grade>0）泊位，键统一大写、去空白。"""
    if not raw:
        return {}
    normalized: dict[str, int] = {}
    for slot_id, grade in raw.items():
        key = str(slot_id).strip().upper()
        if not key:
            continue
        value = int(grade)
        if value > 0:
            normalized[key] = value
    return normalized


@dataclass(frozen=True)
class ReplayWorkOrder:
    """同一批修船问单中的单条回放问单（带核签标注）。"""

    query_id: str
    vessel_query: dict[str, Any]
    relevance: dict[str, int]
    batch_kind: str = BATCH_REGULAR
    has_signed_labels: bool = True

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], idx: int) -> "ReplayWorkOrder":
        query_id = str(raw.get("query_id", f"REPLAY-Q-{idx}")).strip() or f"REPLAY-Q-{idx}"
        vessel_query = dict(raw.get("vessel_query", raw))
        vessel_query["query_id"] = query_id
        relevance = normalize_relevance(raw.get("relevance"))
        batch_kind = str(raw.get("batch_kind", BATCH_REGULAR)).strip().lower() or BATCH_REGULAR
        if batch_kind not in VALID_BATCH_KINDS:
            raise ValueError(
                f"unsupported batch_kind {batch_kind!r} for {query_id!r}, "
                f"expected one of {sorted(VALID_BATCH_KINDS)}"
            )
        has_labels = bool(raw.get("has_signed_labels", True))
        return cls(
            query_id=query_id,
            vessel_query=vessel_query,
            relevance=relevance,
            batch_kind=batch_kind,
            has_signed_labels=bool(has_labels),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "batch_kind": self.batch_kind,
            "has_signed_labels": self.has_signed_labels,
            "relevance": dict(self.relevance),
            "vessel_query": dict(self.vessel_query),
        }


@dataclass(frozen=True)
class ArmReplayOutcome:
    """单条问单在一个版本臂（在用版/待发版）上的回放结果。"""

    arm: str
    generation_id: str
    config_hash: str
    ranked_slot_ids: tuple[str, ...]
    pool_size: int
    reciprocal_rank: float
    ndcg_at_k: float
    recall_at_k: float
    metric_status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "generation_id": self.generation_id,
            "config_hash": self.config_hash,
            "ranked_slot_ids": list(self.ranked_slot_ids),
            "pool_size": self.pool_size,
            "reciprocal_rank": round(self.reciprocal_rank, 6),
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "recall_at_k": round(self.recall_at_k, 6),
            "metric_status": self.metric_status,
        }


@dataclass(frozen=True)
class ReplayOrderVerdict:
    """同一问单跨两版的胜负判定。"""

    query_id: str
    batch_kind: str
    verdict: str
    incumbent_mrr: float
    candidate_mrr: float
    incumbent_ndcg: float
    candidate_ndcg: float
    incumbent_recall: float
    candidate_recall: float
    incumbent_pool_size: int
    candidate_pool_size: int
    signed_label_count: int
    counted_in_decision: bool
    detail: str
    incumbent_outcome: ArmReplayOutcome | None = None
    candidate_outcome: ArmReplayOutcome | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "batch_kind": self.batch_kind,
            "verdict": self.verdict,
            "counted_in_decision": self.counted_in_decision,
            "signed_label_count": self.signed_label_count,
            "incumbent_mrr": round(self.incumbent_mrr, 6),
            "candidate_mrr": round(self.candidate_mrr, 6),
            "incumbent_ndcg": round(self.incumbent_ndcg, 6),
            "candidate_ndcg": round(self.candidate_ndcg, 6),
            "incumbent_recall": round(self.incumbent_recall, 6),
            "candidate_recall": round(self.candidate_recall, 6),
            "incumbent_pool_size": self.incumbent_pool_size,
            "candidate_pool_size": self.candidate_pool_size,
            "detail": self.detail,
            "incumbent_outcome": self.incumbent_outcome.to_dict() if self.incumbent_outcome else None,
            "candidate_outcome": self.candidate_outcome.to_dict() if self.candidate_outcome else None,
        }


@dataclass
class ReplayGateReport:
    """整批问单在两版上的回放门禁报告（绑定世代与配置指纹）。"""

    replay_batch_id: str
    top_k: int
    incumbent_generation_id: str
    candidate_generation_id: str
    incumbent_config_hash: str
    candidate_config_hash: str
    incumbent_version: int
    candidate_version: int
    total_orders: int
    counted_orders: int
    excluded_no_label_orders: int
    excluded_both_empty_orders: int
    regular_verdicts: list[ReplayOrderVerdict] = field(default_factory=list)
    special_verdicts: list[ReplayOrderVerdict] = field(default_factory=list)
    regular_improved: int = 0
    regular_regressed: int = 0
    regular_empty_pool_regressed: int = 0
    regular_ties: int = 0
    special_improved: int = 0
    special_regressed: int = 0
    special_empty_pool_regressed: int = 0
    special_ties: int = 0
    decision: str = DECISION_KEEP_INCUMBENT
    gate_status: str = GATE_BLOCKED_NO_LABELED_ORDERS
    decision_reason: str = ""
    blocking_query_ids: list[str] = field(default_factory=list)
    aggregate_incumbent_mrr: float = 0.0
    aggregate_candidate_mrr: float = 0.0
    aggregate_incumbent_ndcg: float = 0.0
    aggregate_candidate_ndcg: float = 0.0
    replay_fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "replay_batch_id": self.replay_batch_id,
            "top_k": self.top_k,
            "incumbent_generation_id": self.incumbent_generation_id,
            "candidate_generation_id": self.candidate_generation_id,
            "incumbent_config_hash": self.incumbent_config_hash,
            "candidate_config_hash": self.candidate_config_hash,
            "incumbent_version": self.incumbent_version,
            "candidate_version": self.candidate_version,
            "replay_fingerprint": self.replay_fingerprint,
            "total_orders": self.total_orders,
            "counted_orders": self.counted_orders,
            "excluded_no_label_orders": self.excluded_no_label_orders,
            "excluded_both_empty_orders": self.excluded_both_empty_orders,
            "decision": self.decision,
            "gate_status": self.gate_status,
            "decision_reason": self.decision_reason,
            "blocking_query_ids": list(self.blocking_query_ids),
            "regular_summary": {
                "improved": self.regular_improved,
                "regressed": self.regular_regressed,
                "empty_pool_regressed": self.regular_empty_pool_regressed,
                "ties": self.regular_ties,
                "counted": len(self.regular_verdicts),
            },
            "special_summary": {
                "improved": self.special_improved,
                "regressed": self.special_regressed,
                "empty_pool_regressed": self.special_empty_pool_regressed,
                "ties": self.special_ties,
                "counted": len(self.special_verdicts),
            },
            "aggregate_metrics": {
                "incumbent_mrr": round(self.aggregate_incumbent_mrr, 6),
                "candidate_mrr": round(self.aggregate_candidate_mrr, 6),
                "incumbent_ndcg": round(self.aggregate_incumbent_ndcg, 6),
                "candidate_ndcg": round(self.aggregate_candidate_ndcg, 6),
            },
            "regular_verdicts": [v.to_dict() for v in self.regular_verdicts],
            "special_verdicts": [v.to_dict() for v in self.special_verdicts],
        }


@dataclass(frozen=True)
class ReplayReleaseReceipt:
    """发布回执：写清实际启用版本与回放依据。"""

    ok: bool
    status_code: str
    activated_generation_id: str
    activated_version: int
    activated_config_hash: str
    requested_candidate_generation_id: str
    decision: str
    replay_batch_id: str
    replay_fingerprint: str
    publish_result: dict[str, Any] | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "status_code": self.status_code,
            "activated_generation_id": self.activated_generation_id,
            "activated_version": self.activated_version,
            "activated_config_hash": self.activated_config_hash,
            "requested_candidate_generation_id": self.requested_candidate_generation_id,
            "decision": self.decision,
            "replay_batch_id": self.replay_batch_id,
            "replay_fingerprint": self.replay_fingerprint,
            "publish_result": self.publish_result,
            "reason": self.reason,
        }
