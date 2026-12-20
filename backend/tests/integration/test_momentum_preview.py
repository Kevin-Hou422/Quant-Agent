"""动量预演使用独立研究副本和冻结日前的行情。"""

import json
import os
import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

from app.config import settings
from app.db.trial_ledger import BoundaryStore
from tests.conftest import _make_dataset
from tools.research import momentum_preview as mp


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    source = tmp_path / "source" / "alphas.db"
    source.parent.mkdir()
    url = f"sqlite:///{source.as_posix()}"
    monkeypatch.setattr(settings, "database_url", url)
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setattr(settings, "paper_dataset", mp.DATASET)
    monkeypatch.setattr(settings, "price_source", "moomoo")
    monkeypatch.setattr(settings, "paper_start", "2023-01-01")
    monkeypatch.setattr(settings, "paper_end", "2027-12-31")
    store = BoundaryStore()
    store.register(mp.DATASET, pd.Timestamp("2026-12-14"), actor="tester", reason="候选预演")
    store._engine.dispose()
    return source


def test_momentum_only_preview_uses_the_snapshot_and_leaves_test_empty(deployment, tmp_path, monkeypatch):
    days = mp.trading_days("2023-01-01", "2026-12-11")
    panel = _make_dataset(len(days), 12)
    for frame in panel.values():
        frame.index = days
    universe = panel["close"].columns
    monkeypatch.setattr(mp, "registry_spec", lambda name: SimpleNamespace(universe=universe))
    monkeypatch.setattr("app.core.data_engine.dataset_registry.registry_spec",
                        lambda name: SimpleNamespace(universe=universe))

    def load(name, **kwargs):
        assert name == mp.DATASET
        assert kwargs["end"] == "2026-12-11" and kwargs["health_fail_closed"]
        assert not kwargs["use_cache"] and not kwargs["with_fundamentals"]
        return SimpleNamespace(data=panel)

    monkeypatch.setattr(mp, "load_registry_dataset", load)
    before = deployment.read_bytes()
    out = tmp_path / "preview"
    report = mp.preview(out)
    json.dumps(report, allow_nan=False)
    assert deployment.read_bytes() == before
    assert os.environ["DATABASE_URL"] == settings.database_url == f"sqlite:///{deployment.as_posix()}"
    assert report["context"]["test_start"] == "2026-12-14"
    assert report["factor_gate"]["research_boundary"] == "registered"
    assert report["factor_gate"]["partition"]["n_test"] == 0
    verdict = report["strategy"]
    assert verdict["gates"]["research_boundary"]["passed"]
    assert verdict["gates"]["procedure_oos"]["evaluated"]
    assert verdict["spec_hash"] == verdict["evaluated_spec_hash"]
    spec = verdict["executable_spec"]
    key = report["candidate_id_in_copy"]
    assert spec["factors"] == {key: mp.MOMENTUM}
    assert spec["combo_weights"] == {key: 1.0}
    assert report["shadow_only"] == mp.SHADOW
    with sqlite3.connect(out / "research.db") as conn:
        assert conn.execute("SELECT dsl, status FROM alpha_records").fetchall() == [(mp.MOMENTUM, "candidate")]
        assert conn.execute("SELECT count(*) FROM holdout_usages").fetchone() == (0,)


def test_wrong_source_and_out_of_range_bars_are_refused(deployment, tmp_path, monkeypatch):
    out = tmp_path / "preview"
    monkeypatch.setattr(settings, "price_source", "yahoo")
    with pytest.raises(mp.PreviewRefused, match="moomoo"):
        mp.preview(out)
    assert not out.exists()
    monkeypatch.setattr(settings, "price_source", "moomoo")
    bad = pd.DataFrame({"A": [1.0]}, index=[pd.Timestamp("2026-12-14")])
    monkeypatch.setattr(mp, "load_registry_dataset", lambda *a, **kw: SimpleNamespace(data={"open": bad}))
    with pytest.raises(mp.PreviewRefused, match="交易日"):
        mp.preview(out)
    assert settings.database_url == os.environ["DATABASE_URL"] == f"sqlite:///{deployment.as_posix()}"
    assert not (out / "momentum_preview.json").exists()
