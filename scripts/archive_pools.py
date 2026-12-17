"""每日存档:把涨停 / 炸板 / 跌停 / 昨日涨停 / 强势 五个股池原样保存。

规则(需求文档第 3 节):
- 每个交易日一个目录 archive/raw/YYYYMMDD/,保存后不再修改;已存在的日期直接跳过,绝不覆盖。
- 原样保存接口返回的全部行和列(含创业板等),主板过滤留到下游做。
- 当天数据只在北京时间 15:05 之后存,避免把盘中快照当成收盘数据。
- 涨停池为空视为"取不到",不落盘(防止把接口的空返回当成真实的 0 涨停)。

用法:
  python scripts/archive_pools.py              存最近一个已收盘的交易日
  python scripts/archive_pools.py --backfill   把接口还能取到的历史日期全部补存(manifest 里标记 backfill)
  python scripts/archive_pools.py --date 20261109
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "archive" / "raw"
BJ = timezone(timedelta(hours=8))
BACKFILL_WINDOW = 30  # 接口自己声明的上限:最近 30 个交易日

POOLS = {
    "zt": ak.stock_zt_pool_em,              # 涨停股池
    "zb": ak.stock_zt_pool_zbgc_em,         # 炸板股池
    "dt": ak.stock_zt_pool_dtgc_em,         # 跌停股池
    "previous": ak.stock_zt_pool_previous_em,  # 昨日涨停股池(今日表现)
    "strong": ak.stock_zt_pool_strong_em,   # 强势股池
}


def closed_trade_days() -> list[str]:
    """到此刻为止已经收盘的交易日,升序。"""
    cal = pd.to_datetime(ak.tool_trade_date_hist_sina()["trade_date"])
    now = datetime.now(BJ)
    today = pd.Timestamp(now.date())
    days = [d for d in cal if d < today]
    if (cal == today).any() and (now.hour, now.minute) >= (15, 5):
        days.append(today)
    return [d.strftime("%Y%m%d") for d in days]


def fetch(fn, date: str, retries: int = 3) -> pd.DataFrame:
    last: Exception | None = None
    for i in range(retries):
        try:
            return fn(date=date)
        except ValueError:
            raise  # 接口明确说超出可取范围,重试没有意义
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"重试 {retries} 次仍失败: {last}")


def archive_day(date: str, mode: str) -> str:
    day_dir = RAW / date
    if (day_dir / "manifest.json").exists():
        return "skip(已存档)"
    frames: dict[str, pd.DataFrame] = {}
    errors: dict[str, str] = {}
    for name, fn in POOLS.items():
        try:
            frames[name] = fetch(fn, date)
        except Exception as e:  # noqa: BLE001
            errors[name] = f"{type(e).__name__}: {e}"[:300]
        time.sleep(1.2)
    if "zt" not in frames or frames["zt"].empty:
        return f"unavailable(涨停池取不到或为空) {errors.get('zt', '')}"

    tmp = RAW / f".tmp_{date}"
    if tmp.exists():  # 上次中途失败留下的半截目录
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    files = {}
    for name, df in frames.items():
        p = tmp / f"{name}.csv"
        # 代码列保持字符串,防止 000001 丢前导零
        if "代码" in df.columns:  # 当天该股池为空时(如无跌停),接口返回不带列的空表
            df = df.astype({"代码": str})
        df.to_csv(p, index=False, encoding="utf-8-sig", lineterminator="\n")
        files[f"{name}.csv"] = {
            "rows": int(len(df)),
            "columns": [str(c) for c in df.columns],
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
    manifest = {
        "trade_date": date,
        "mode": mode,  # daily = 当日收盘后存;backfill = 事后补存
        "fetched_at": datetime.now(BJ).isoformat(timespec="seconds"),
        "source": "AKShare / 东方财富",
        "akshare_version": ak.__version__,
        "files": files,
        "errors": errors,
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.rename(day_dir)  # 全部写完再改名,不留半截目录
    return "saved " + ", ".join(f"{k}={v['rows']}" for k, v in files.items()) + (f" 缺失={list(errors)}" if errors else "")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--date")
    ap.add_argument("--backfill", action="store_true")
    args = ap.parse_args()

    days = closed_trade_days()
    if args.date:
        if args.date not in days:
            print(f"{args.date} 不是已收盘的交易日,不存档")
            return 1
        targets = [args.date]
    elif args.backfill:
        targets = days[-BACKFILL_WINDOW:]
    else:
        targets = [days[-1]]

    today = datetime.now(BJ).strftime("%Y%m%d")
    failed = False
    for d in targets:
        # 只有交易日当天收盘后存的才算 daily,其余一律标 backfill
        status = archive_day(d, "daily" if d == today else "backfill")
        print(d, status)
        if status.startswith("unavailable") and not args.backfill:
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
