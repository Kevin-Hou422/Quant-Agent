"""将本地复核过的 momentum_preview 档案登记为待准入草案。仅限停写窗口。"""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.config import settings
from app.core.alpha_engine.ic_metrics import never_evaluated
from app.core.portfolio_manager.executable_spec import spec_hash
from app.db.alpha_store import AlphaRecord
from app.db.experiment import DSL, NAME, check_record, require
from app.db.strategy_store import StrategyConfig, StrategyStore
from app.db.trial_ledger import TrialCount, TrialRun, TrialRunState
from app.tasks.backup import _sqlite_path_from_url


def propose(report: Path, report_sha256: str, expected_spec_hash: str) -> int:
    """只接受本机可信预演产物。逐字节核对外部复核摘要，三项写入共用一个事务。"""
    payload = report.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == report_sha256, "预演文件摘要有变更")
    r = json.loads(payload)
    v = r["strategy"]
    spec = v["executable_spec"]
    require(r["scope"] == "isolated_preview" and expected_spec_hash == v["spec_hash"], "请核对预演范围及规格")
    db = _sqlite_path_from_url(settings.database_url)
    require(db and db.is_file() and settings.execution_mode == "off", "请在本机已有主库的停写窗口登记")
    key = r["candidate_id_in_copy"]
    v["experiment_scope"] = dict(factor_id=key, factor_gate=r["factor_gate"], input=r["input"],
                                 comparisons=r["comparisons"], report_sha256=report_sha256)
    v["experiment_digest"] = spec_hash(v)
    cfg = StrategyConfig(factors=[key], combo_weights=spec["combo_weights"], aum=spec["aum"],
                         method=spec["method"], no_trade_band=spec["no_trade_band"],
                         name=NAME, status="pending_admit", passed=False, verdict=v, **r["proposal_metrics"])
    engine = create_engine(settings.database_url)
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql("BEGIN IMMEDIATE")
            with Session(bind=conn, expire_on_commit=False) as s:
                trials = s.get(TrialCount, 1)
                require(trials and trials.total + 1 == v["n_trials"], "试验总数已变化，请重新预演")
                require(s.scalar(select(TrialRunState).where(TrialRunState.status.in_(("running", "incomplete")))) is None,
                        "存在待结案试验")
                # 与 AlphaStore 的兼容列对齐，旧库 DDL 与提案同事务回滚。
                for table, columns in {
                    "paper_fills": {"traded_weight": "FLOAT", "unfilled_weight": "FLOAT"},
                    "alpha_records": {"clock_version": "VARCHAR(16)", "ic_mean": "FLOAT", "ic_metrics": "TEXT"},
                    "alpha_ic_history": {"clock_version": "VARCHAR(16)", "is_forward": "BOOLEAN DEFAULT 0"},
                }.items():
                    have = {row[1] for row in conn.exec_driver_sql(f"PRAGMA table_info({table})")}
                    for column, kind in columns.items():
                        if have and column not in have:
                            conn.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
                reuse = r.get("reuse_candidate")
                if reuse is None:
                    candidate = AlphaRecord(dsl=DSL, hypothesis="12 个月动量实验", status="candidate",
                                            clock_version=v["clock_version"], ic_metrics=never_evaluated("save")["ic_metrics"])
                    s.add(candidate)
                    s.flush()
                    require(str(candidate.id) == key, "候选编号变化，请重新预演")
                else:
                    require(type(reuse) is int and str(reuse) == key, "复用候选编号与预演有差异")
                    candidate = s.get(AlphaRecord, reuse)
                    require(candidate and candidate.clock_version == v["clock_version"] == spec["clock"],
                            "复用候选缺失或交易时钟变化")
                    # check_record 在同一事务内复核状态、表达式与正式规格。
                trials.total += 1
                trials.updated_at = datetime.utcnow()
                s.add(TrialRun(run_id=report_sha256, source="momentum_experiment", n=1))
                rec = StrategyStore._record(cfg)
                s.add(rec)
                s.flush()
                check_record(s, rec)
                s.commit()
                return rec.id
    finally:
        engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--report-sha256", required=True)
    parser.add_argument("--spec-hash", required=True)
    args = parser.parse_args()
    print(propose(args.report, args.report_sha256, args.spec_hash))
