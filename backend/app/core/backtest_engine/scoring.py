"""研究评分窗口。预热只影响起点，区间内空仓日与零收益日照常计入。"""
import numpy as np
import pandas as pd

from app.core.data_engine.data_partitioner import WalkForwardPartitioner


def first_signal(signal: pd.DataFrame) -> int:
    valid = np.isfinite(signal.to_numpy(dtype=float)).any(axis=1)
    if not valid.any():
        raise ValueError("评分区间缺少有效信号")
    return int(valid.argmax())


def scoring_folds(panel, warmup: int, n_splits: int, embargo: int, train: int = 120):
    """保留完整历史供特征计算，初始训练段吸收余数，末折结束于选择段末日。"""
    dates = panel["close"].index
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("评分日期须唯一且递增")
    if n_splits < 2 or train < 20 or embargo < 0:
        raise ValueError("Walk-Forward 分折参数无效")
    available = len(dates) - warmup - train - embargo
    if available < 5 * n_splits:
        raise ValueError("Walk-Forward 预热后交易日不足")
    partitioner = WalkForwardPartitioner(
        n_splits=n_splits, min_train_days=warmup + train + available % n_splits,
        embargo_days=embargo,
    )
    folds = partitioner.get_folds(panel)
    if len(folds) != n_splits or folds[-1].oos_end != dates[-1]:
        raise ValueError("Walk-Forward 分折与评分日历不符")
    return folds
