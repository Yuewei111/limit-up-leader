"""第 1 步(第二来源):用 AKShare 的东方财富接口下载主板不复权日线,落到 data/daily_em/。

为什么有两个下载脚本:
- baostock(download_daily.py)带前收盘价、ST 标记、停牌状态,是首选,但服务器时通时断。
- 东财这份带"涨跌额",可以反推前收盘价(前收盘 = 收盘 − 涨跌额),用来和 baostock 互相核对,
  baostock 迟迟下不完时也能先用它还原涨停。它没有 ST 标记,ST 仍要靠 baostock。

东财会限流:连续失败就休息几分钟再继续。断点续传:已有文件的股票跳过。
股票范围取自 data/stock_basic.csv(由 download_daily.py 生成,含已退市股票)。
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
OUT = DATA / "daily_em"
START = "20150101"
PAUSE = 0.8          # 每只之间的间隔,秒
COOL_DOWN = 420      # 触发限流后的休息时间,秒
MAX_COOL_DOWNS = 40  # 休息这么多次还不行就退出,稍后重跑


def universe() -> list[str]:
    basic = pd.read_csv(DATA / "stock_basic.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    m = basic[(basic["type"] == "1") & basic["code"].str.match(r"^(sh\.60|sz\.00)")]
    m = m[(m["outDate"] == "") | (m["outDate"] >= "2015-01-01")]
    return sorted(c.split(".")[1] for c in m["code"])


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    OUT.mkdir(parents=True, exist_ok=True)
    end = datetime.now().strftime("%Y%m%d")
    codes = universe()
    todo = [c for c in codes if not (OUT / f"{c}.parquet").exists()]
    print(f"主板 {len(codes)} 只,待下载 {len(todo)} 只,截止 {end}")

    empty: list[str] = []
    streak = cool_downs = done = 0
    t0 = time.time()
    i = 0
    while i < len(todo):
        code = todo[i]
        try:
            df = ak.stock_zh_a_hist(symbol=code, period="daily", start_date=START, end_date=end, adjust="")
            if df.empty:
                empty.append(code)  # 不落盘,留给以后查原因
            else:
                df["股票代码"] = df["股票代码"].astype(str)
                tmp = OUT / f"{code}.parquet.tmp"
                df.to_parquet(tmp, index=False)
                tmp.replace(OUT / f"{code}.parquet")
                done += 1
            streak = 0
            i += 1
        except Exception as e:  # noqa: BLE001
            streak += 1
            print(f"[FAIL] {code}: {type(e).__name__}: {str(e)[:100]}")
            if streak >= 3:
                cool_downs += 1
                if cool_downs > MAX_COOL_DOWNS:
                    print("休息次数用完,退出。稍后重跑即可续传。")
                    break
                print(f"连续失败,多半是限流,休息 {COOL_DOWN} 秒(第 {cool_downs} 次) {datetime.now():%H:%M:%S}")
                time.sleep(COOL_DOWN)
                streak = 0
            else:
                time.sleep(5)
            continue  # 同一只再试
        if (i % 50 == 0) or i == len(todo):
            el = time.time() - t0
            print(f"{i}/{len(todo)}  已用 {el / 60:.1f} 分钟  预计还需 {el / max(i, 1) * (len(todo) - i) / 60:.1f} 分钟  "
                  f"空 {len(empty)}  {datetime.now():%H:%M:%S}")
        time.sleep(PAUSE)

    (DATA / "empty_em.txt").write_text("\n".join(empty), encoding="utf-8")
    have = sum(1 for c in codes if (OUT / f"{c}.parquet").exists())
    print(f"完成:{have}/{len(codes)} 只已落盘,返回空表 {len(empty)} 只")
    return 0 if have + len(empty) >= len(codes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
