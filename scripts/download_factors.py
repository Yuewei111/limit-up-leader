"""下载新浪的后复权因子(每只股票只有除权除息日那几行),用来修正除权日的前收盘价。

背景:东财不复权日线的"涨跌额"是对着前一天的原始收盘价算的,没有扣掉分红送股。
交易所算涨停价用的是除权除息参考价:参考价 = 前一天收盘价 × 前一天的因子 ÷ 当天的因子。
因子没变的日子(绝大多数),参考价就等于前一天收盘价。

断点续传:已有文件的跳过。股票范围取自 data/stock_basic.csv。
"""
from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "factor_sina"
PAUSE = 0.5
COOL_DOWN = 300


def universe() -> list[str]:
    basic = pd.read_csv(DATA / "stock_basic.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    m = basic[(basic["type"] == "1") & basic["code"].str.match(r"^(sh\.60|sz\.00)")]
    m = m[(m["outDate"] == "") | (m["outDate"] >= "2015-01-01")]
    return sorted(c.split(".")[1] for c in m["code"])


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    OUT.mkdir(parents=True, exist_ok=True)
    codes = universe()
    todo = [c for c in codes if not (OUT / f"{c}.parquet").exists()]
    print(f"主板 {len(codes)} 只,待下载 {len(todo)} 只")
    failed: dict[str, str] = {}
    streak = cool = i = 0
    tries: dict[str, int] = {}
    t0 = time.time()
    while i < len(todo):
        code = todo[i]
        sym = ("sh" if code.startswith("6") else "sz") + code
        try:
            f = ak.stock_zh_a_daily(symbol=sym, adjust="hfq-factor")
            f = pd.DataFrame({"code": code, "date": pd.to_datetime(f["date"]).dt.date,
                              "hfq_factor": pd.to_numeric(f["hfq_factor"])})
            if f.empty or f["hfq_factor"].isna().any() or (f["hfq_factor"] <= 0).any():
                raise ValueError("因子为空或非正")
            tmp = OUT / f"{code}.parquet.tmp"
            f.to_parquet(tmp, index=False)
            tmp.replace(OUT / f"{code}.parquet")
            streak = 0
            i += 1
        except Exception as e:  # noqa: BLE001
            tries[code] = tries.get(code, 0) + 1
            streak += 1
            if streak >= 4 and cool < 20:  # 连着几只都失败,多半是被限流
                cool += 1
                print(f"连续失败,休息 {COOL_DOWN} 秒(第 {cool} 次) {datetime.now():%H:%M:%S}")
                time.sleep(COOL_DOWN)
                streak = 0
                continue
            if tries[code] >= 3:  # 只有这一只反复失败,记下来跳过
                failed[code] = f"{type(e).__name__}: {str(e)[:120]}"
                print(f"[FAIL] {code}: {failed[code]}")
                i += 1
            else:
                time.sleep(3)
            continue
        if i % 200 == 0 or i == len(todo):
            el = time.time() - t0
            print(f"{i}/{len(todo)}  已用 {el / 60:.1f} 分钟  预计还需 {el / max(i, 1) * (len(todo) - i) / 60:.1f} 分钟  失败 {len(failed)}")
        time.sleep(PAUSE)

    (DATA / "failed_factor.txt").write_text("\n".join(f"{k}\t{v}" for k, v in failed.items()), encoding="utf-8")
    have = sum(1 for c in codes if (OUT / f"{c}.parquet").exists())
    print(f"完成:{have}/{len(codes)} 只,失败 {len(failed)} 只")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
