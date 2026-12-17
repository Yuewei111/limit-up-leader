"""读库的唯一入口,负责回测期隔离。

研究阶段一律用 connect():得到的 bars 视图只含 HOLDOUT_START 之前的数据,回测期读不到。
只有两种情况可以传 allow_holdout=True,并且要在调用处写明原因:
  1. 核对数据本身对不对(例如和存档的涨停池比名单),不涉及任何指标或模型的效果;
  2. 模型定稿之后的那一次回测,以及上线后的每日运行。
"""
from __future__ import annotations

import duckdb

from pipeline.config import DB_PATH, HOLDOUT_START


def connect(allow_holdout: bool = False, reason: str = "") -> duckdb.DuckDBPyConnection:
    if allow_holdout and not reason.strip():
        raise ValueError("读回测期数据必须写明 reason")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute("set threads = 4; set memory_limit = '3GB'")
    where = "" if allow_holdout else f"where date < date '{HOLDOUT_START}'"
    con.execute(f"create temp view bars as select * from bars_all {where}")
    have = {r[0] for r in con.execute("select table_name from information_schema.tables").fetchall()}
    for t in ("market", "sector"):
        if f"{t}_all" in have:
            con.execute(f"create temp view {t} as select * from {t}_all {where}")
    if "features_all" in have:
        # 标签用到之后两个交易日的数据,所以测算期最后两天的样本(答案落在回测期里)也一并挡掉
        fwhere = "" if allow_holdout else (
            f"where date < date '{HOLDOUT_START}' and next_date < date '{HOLDOUT_START}' "
            f"and (n2_date is null or n2_date < date '{HOLDOUT_START}') "
            # 持有口径的卖出日如果落在回测期里,这个收益也不能给研究用
            f"and (hold_sell_date is null or hold_sell_date < date '{HOLDOUT_START}') "
            f"and (hold_close_date is null or hold_close_date < date '{HOLDOUT_START}')")
        con.execute(f"create temp view features as select * from features_all {fwhere}")
    if "candidates_all" in have:
        cwhere = "" if allow_holdout else (
            f"where date < date '{HOLDOUT_START}' and next_date < date '{HOLDOUT_START}' "
            f"and (n2_date is null or n2_date < date '{HOLDOUT_START}') "
            f"and (hold_sell_date is null or hold_sell_date < date '{HOLDOUT_START}')")
        con.execute(f"create temp view candidates as select * from candidates_all {cwhere}")
    if allow_holdout:
        print(f"[注意] 本次连接可读回测期数据。原因:{reason}")
    return con
