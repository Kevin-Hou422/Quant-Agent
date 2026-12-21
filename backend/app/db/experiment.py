"""首轮 B 级实验。准入范围绑定到单份提案，因子继续留在 candidate。"""

import json
import math

from sqlalchemy import select

from app.config import settings
from app.core.lifecycle.promotion_gate import grade_paper_entry
from app.core.lifecycle.validation_design import design_hash
from app.core.portfolio_manager.executable_spec import spec_hash, verify_against_runtime
from app.db.alpha_store import AlphaRecord
from app.db.strategy_store import IllegalStrategyTransition, StrategyDecision
from app.db.trial_ledger import FrozenBoundary

NAME = "momentum-experiment"
DSL = "rank(ts_delta(log(close),252))"
DATASET = "us_broad_large"
# 每一步独立留痕。工程联调后才可申请记录前向证据。
PATH = ("pending_admit", "proposed", "approved", "integration", "paper_running", "verified_active")
ACTIONS = ("admit", "approve", "start_integration", "start_paper_running", "verify")


def require(condition, message):
    if not condition:
        raise IllegalStrategyTransition(message)


def experimental(rec):
    return getattr(rec, "name", "") == NAME or '"experiment_scope"' in (getattr(rec, "verdict", None) or "")


def validate(v, candidate, boundary):
    """核对原始研究门、当前部署与单一候选，实验仅容许统计门失利。"""
    scope = v["experiment_scope"]
    f = scope["factor_gate"]
    key = scope["factor_id"]
    spec = v["executable_spec"]
    gates = v["gates"]
    p = f["partition"]
    allowed, grade = grade_paper_entry(v)
    require(allowed and grade["grade"] == "B" and v["paper_grade"] == "B"
            and v["paper_entry"]["allowed"] is True and v["passed"] is False
            and not v.get("paper_entry_blocked") and not v.get("degraded"), "需要完整的 B 级实验评估")
    require(all(gates[k]["passed"] for k in ("research_boundary", "fundamentals_quality", "fundamentals_policy"))
            and set(grade["gates_failed"]) <= {"frozen_spec", "procedure_oos"}, "基础准入门异常")
    require(boundary and boundary.actor.strip() and boundary.reason.strip()
            and boundary.test_start == p["pinned_start"] == gates["research_boundary"]["test_start"]
            and gates["research_boundary"]["dataset_key"] == DATASET
            and f["research_boundary"] == "registered" and not p["degraded"] and p["n_test"] == 0
            and f["held_out_test"] is None and f["diagnostic_only"] is False, "研究边界或留出段异常")
    require(f["passed"] is False and f["reasons"] and f["valid_folds"] == f["n_folds"] == 5
            and len(f["fold_reports"]) == f["valid_folds"]
            and f["n_trials_source"] == "global" and f["n_trials"] == v["n_trials"]
            and all(math.isfinite(f[k]) for k in ("min_oos_sharpe", "deflated_sharpe", "t_stat")),
            "因子严格门需要完整的五折评估")
    for k in ("frozen_spec", "procedure_oos"):
        g = gates[k]
        require(g["evaluated"] and len(g["segments"]) == 5 and g["scored_days"] > 0
                and all(math.isfinite(g[m]) for m in ("sharpe", "deflated_sharpe", "t_stat")),
                "策略评估样本或统计值异常")
    require(candidate and candidate.status == "candidate" and str(candidate.id) == key
            and candidate.dsl == f["dsl"] == DSL and spec["factors"] == {key: DSL}
            and spec["combo_weights"] == {key: 1.0}, "候选成分或权重变更")
    require(spec["method"] == "ic_weighted" and spec["risk_limits"]["long_only"]
            and not spec["trading"]["allow_short"] and spec["trading"]["broker"] == "moomoo_us",
            "首轮采用 moomoo 美股单因子只做多策略")
    require(spec_hash(spec) == v["spec_hash"] == v["evaluated_spec_hash"]
            and design_hash(v["validation_design"]) == v["validation_design_hash"]
            and spec["validation"]["passed"] and spec["execution"]["account_id"] > 0
            and spec["data"] == {"dataset": DATASET, "price_source": "moomoo"}
            and scope["input"]["price_source"] == "moomoo"
            and scope["input"]["clock_version"] == f["clock_version"] == spec["clock"]
            and not verify_against_runtime(spec, {key: DSL}, settings.paper_aum, settings=settings),
            "执行规格、账户、验证设计或部署参数变更")


def check_record(session, rec):
    """状态迁移、每日组合与上线预检共用同一份资格核对。"""
    try:
        v = json.loads(rec.verdict)
        digest = v.pop("experiment_digest")
        require(spec_hash(v) == digest and rec.name == NAME and rec.passed is False, "实验研究档案有变更")
        candidate = session.get(AlphaRecord, int(v["experiment_scope"]["factor_id"]))
        validate(v, candidate, session.get(FrozenBoundary, DATASET))
        spec = v["executable_spec"]
        require(json.loads(rec.factors) == list(spec["factors"]) and json.loads(rec.combo_weights) == spec["combo_weights"]
                and (rec.aum, rec.method, rec.no_trade_band) == (spec["aum"], spec["method"], spec["no_trade_band"]),
                "策略记录与执行规格存在差异")
        decisions = session.scalars(select(StrategyDecision).where(
            StrategyDecision.strategy_id == rec.id).order_by(StrategyDecision.id)).all()
        expected = list(zip(PATH, PATH[1:], ACTIONS))[:PATH.index(rec.status)]
        require([(d.from_status, d.to_status, d.decision) for d in decisions] == expected
                and all(d.reason.endswith(v["spec_hash"]) for d in decisions), "实验审批谱系异常")
        return v["spec_hash"]
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        raise IllegalStrategyTransition("实验档案或登记资料缺失") from exc


def authorize(session, rec, target, action, actor, reason, expected_hash):
    if target in ("retired", "rejected"):
        return reason
    digest = check_record(session, rec)
    require((rec.status, target, action) in zip(PATH, PATH[1:], ACTIONS), "实验策略须逐步准入、批准、联调和启动")
    if target == "verified_active":
        from app.core.lifecycle.validation_design import check_registered_activation
        from app.db.evidence_store import StrategyEvidence
        rows = session.scalars(select(StrategyEvidence).where(
            StrategyEvidence.strategy_id == rec.id, StrategyEvidence.spec_hash == digest,
            StrategyEvidence.evidence_class == "forward").order_by(StrategyEvidence.date))
        ok, _ = check_registered_activation(rec, rows)
        require(ok, "实验策略须通过预登记验证门")
    require(expected_hash == digest and actor.strip() and actor.strip() != "human" and reason.partition(" | ")[0].strip(),
            "请核对完整 spec_hash，填写操作人和理由")
    return f"{reason.strip()} | spec_hash={digest}"
