"""第 0 步:逐个试跑数据接口,记录是否可用、返回的列和样例。

只读真实接口,不造任何数据。结果写到 docs/probe/ 下,供接口实测说明引用。
用法: .venv\\Scripts\\python.exe scripts\\probe_interfaces.py
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import akshare as ak
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "docs" / "probe"
OUT.mkdir(parents=True, exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")

results: dict[str, dict] = {}


def probe(name: str, fn, **kwargs) -> pd.DataFrame | None:
    t0 = time.time()
    try:
        df = fn(**kwargs)
        info = {
            "ok": True,
            "kwargs": kwargs,
            "rows": int(len(df)),
            "columns": [str(c) for c in df.columns],
            "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
            "head": json.loads(df.head(3).to_json(orient="records", force_ascii=False, date_format="iso")),
            "tail": json.loads(df.tail(2).to_json(orient="records", force_ascii=False, date_format="iso")),
            "seconds": round(time.time() - t0, 2),
        }
        print(f"[OK]   {name}: {len(df)} 行, {info['seconds']}s, 列={info['columns']}")
    except Exception as e:  # noqa: BLE001  试跑阶段要记下所有失败
        df = None
        info = {
            "ok": False,
            "kwargs": kwargs,
            "error": f"{type(e).__name__}: {e}"[:500],
            "trace_tail": traceback.format_exc()[-600:],
            "seconds": round(time.time() - t0, 2),
        }
        print(f"[FAIL] {name}: {info['error'][:200]}")
    results[name] = info
    time.sleep(1.5)
    return df


# ---- 交易日历 ----
cal = probe("tool_trade_date_hist_sina", ak.tool_trade_date_hist_sina)
trade_days: list[str] = []
if cal is not None:
    days = pd.to_datetime(cal["trade_date"])
    today = pd.Timestamp(datetime.now().date())
    trade_days = [d.strftime("%Y%m%d") for d in days[days < today]]  # 只取今天之前、已收盘的交易日
last_day = trade_days[-1] if trade_days else None
print("最近一个已收盘交易日:", last_day)

# ---- 历史日线(东方财富 / 新浪 / 腾讯 三个来源) ----
probe("stock_zh_a_hist[000001,2016]", ak.stock_zh_a_hist, symbol="000001", period="daily",
      start_date="20160101", end_date="20160131", adjust="")
probe("stock_zh_a_hist[600519,recent]", ak.stock_zh_a_hist, symbol="600519", period="daily",
      start_date="20261001", end_date="20261110", adjust="")
probe("stock_zh_a_daily[sina,sz000001]", ak.stock_zh_a_daily, symbol="sz000001",
      start_date="20160101", end_date="20160131", adjust="")
probe("stock_zh_a_hist_tx[tencent,sz000001]", ak.stock_zh_a_hist_tx, symbol="sz000001",
      start_date="20160101", end_date="20160131", adjust="")

# ---- 涨停 / 炸板 / 跌停 / 昨日涨停 / 强势 股池 ----
if last_day:
    probe("stock_zt_pool_em", ak.stock_zt_pool_em, date=last_day)
    probe("stock_zt_pool_zbgc_em", ak.stock_zt_pool_zbgc_em, date=last_day)
    probe("stock_zt_pool_dtgc_em", ak.stock_zt_pool_dtgc_em, date=last_day)
    probe("stock_zt_pool_previous_em", ak.stock_zt_pool_previous_em, date=last_day)
    probe("stock_zt_pool_strong_em", ak.stock_zt_pool_strong_em, date=last_day)

# ---- 股票列表 / 行业分类 / 更名历史(ST 调研) ----
probe("stock_info_a_code_name", ak.stock_info_a_code_name)
probe("stock_board_industry_name_em", ak.stock_board_industry_name_em)
probe("stock_board_industry_cons_em[银行]", ak.stock_board_industry_cons_em, symbol="银行")
probe("stock_individual_info_em[000001]", ak.stock_individual_info_em, symbol="000001")
probe("stock_info_change_name[000004]", ak.stock_info_change_name, symbol="000004")
probe("stock_zh_a_st_em", ak.stock_zh_a_st_em)
probe("stock_info_sz_delist", ak.stock_info_sz_delist, symbol="终止上市公司")
probe("stock_info_sh_delist", ak.stock_info_sh_delist, symbol="全部")

# ---- 沪深 300 ----
probe("stock_zh_index_daily[sh000300]", ak.stock_zh_index_daily, symbol="sh000300")
probe("index_zh_a_hist[000300]", ak.index_zh_a_hist, symbol="000300", period="daily",
      start_date="20160101", end_date="20160131")

# ---- 涨停池能回溯多远:从近到远按交易日间隔试 ----
depth: list[dict] = []
if trade_days:
    for back in [1, 5, 10, 15, 20, 25, 30, 40, 60, 120, 250]:
        if back > len(trade_days):
            break
        d = trade_days[-back]
        row = {"back_trading_days": back, "date": d}
        for nm, fn in [("zt", ak.stock_zt_pool_em), ("zb", ak.stock_zt_pool_zbgc_em), ("dt", ak.stock_zt_pool_dtgc_em)]:
            try:
                row[nm] = int(len(fn(date=d)))
            except Exception as e:  # noqa: BLE001
                row[nm] = f"ERR {type(e).__name__}: {str(e)[:80]}"
            time.sleep(1.2)
        depth.append(row)
        print("回溯", row)

(OUT / "akshare_probe.json").write_text(
    json.dumps({"run_at": datetime.now().isoformat(timespec="seconds"), "akshare": ak.__version__,
                "last_closed_trade_day": last_day, "interfaces": results, "zt_pool_depth": depth},
               ensure_ascii=False, indent=2), encoding="utf-8")
print("已写入", OUT / "akshare_probe.json")
