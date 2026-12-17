"""下载 2009–2015 年的主板日线和后复权因子(baostock),用于"倒着的样本外"检验。规则见 docs/pre2015/PREREGISTRATION.md。

- 股票范围:沪深主板(60、00 开头),2015 年底前上市、2009 年以后还在交易的,含这期间退市的。
- 每只股票两个文件:data/pre2015/bs/<代码>.parquet(不复权日线)、data/pre2015/adj/<代码>.parquet(后复权因子,只有除权日)。
- 断点续传:两个文件都在就跳过。写完临时文件再改名。连续失败多半是服务器不稳,停下来稍后重跑。
- 这份数据单独存放,不进主数据库。

用法:
  python scripts/download_pre2015.py                全部
  python scripts/download_pre2015.py --shard 0/4    只下第 0 份(开几个进程并行)
  python scripts/download_pre2015.py --limit 3      试跑
"""
from __future__ import annotations

import argparse
import socket
import sys
import time
from pathlib import Path

import baostock as bs
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT_BS, OUT_ADJ = DATA / "pre2015" / "bs", DATA / "pre2015" / "adj"
START, END = "2009-01-01", "2015-12-31"
FIELDS = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,isST"
NUMERIC = ["open", "high", "low", "close", "preclose", "volume", "amount", "turn", "pctChg"]
MAX_STREAK = 8
PAUSE = 1.0        # 每只之间停一下。2026-12-13 用 4 个进程、失败就反复重新登录,被 baostock 拉进了黑名单
BACKOFF = 60       # 失败后等这么久再试


class Blacklisted(RuntimeError):
    pass


def login() -> None:
    socket.setdefaulttimeout(45)
    lg = bs.login()
    if lg.error_code != "0":
        if "黑名单" in str(lg.error_msg):
            raise Blacklisted(lg.error_msg)
        raise RuntimeError(f"登录失败 {lg.error_msg}")
    import baostock.common.context as ctx
    ctx.default_socket.settimeout(45)   # 不设超时,服务器不回应会一直卡住


def rows_of(rs) -> pd.DataFrame:
    if rs.error_code != "0":
        raise RuntimeError(f"{rs.error_code} {rs.error_msg}")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    if rs.error_code != "0":   # 翻页中途出错时 next() 只是返回 False,不检查会把半截数据当成完整的
        raise RuntimeError(f"翻页中断 {rs.error_code} {rs.error_msg}")
    return pd.DataFrame(rows, columns=rs.fields)


def universe() -> pd.DataFrame:
    b = pd.read_csv(DATA / "stock_basic.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    m = b[(b["type"] == "1") & b["code"].str.match(r"^(sh\.60|sz\.00)")]
    m = m[(m["ipoDate"] <= END) & ((m["outDate"] == "") | (m["outDate"] >= START))]
    return m.sort_values("code").reset_index(drop=True)


def save(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def fetch(code: str, out_date: str) -> None:
    k = rows_of(bs.query_history_k_data_plus(code, FIELDS, start_date=START, end_date=END, frequency="d", adjustflag="3"))
    if k.empty:
        raise RuntimeError("日线为空")
    target = min(out_date, END) if out_date else END
    if pd.Timestamp(k["date"].iloc[-1]) < pd.Timestamp(target) - pd.Timedelta(days=12):
        raise RuntimeError(f"日线不完整,最后一行 {k['date'].iloc[-1]},应接近 {target}")
    for c in NUMERIC:
        k[c] = pd.to_numeric(k[c], errors="coerce")
    a = rows_of(bs.query_adjust_factor(code=code, start_date="1990-01-01", end_date=END))
    for c in ("foreAdjustFactor", "backAdjustFactor", "adjustFactor"):
        if c in a:
            a[c] = pd.to_numeric(a[c], errors="coerce")
    save(k, OUT_BS / f"{code}.parquet")
    save(a, OUT_ADJ / f"{code}.parquet")   # 没有除权记录的股票也存一个空表,表示查过了


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    OUT_BS.mkdir(parents=True, exist_ok=True)
    OUT_ADJ.mkdir(parents=True, exist_ok=True)
    uni = universe()
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        uni = uni.iloc[i::n]
    if a.limit:
        uni = uni.head(a.limit)
    todo = [(c, o) for c, o in zip(uni["code"], uni["outDate"])
            if not ((OUT_BS / f"{c}.parquet").exists() and (OUT_ADJ / f"{c}.parquet").exists())]
    print(f"目标 {len(uni)} 只,待下载 {len(todo)} 只", flush=True)
    try:
        login()
    except Blacklisted as e:
        print(f"被 baostock 列入黑名单,停止,不要反复重试: {e}")
        return 3
    except Exception as e:  # noqa: BLE001
        print(f"登录失败: {e}")
        return 2
    failed, streak, t0 = [], 0, time.time()
    for k, (code, out_date) in enumerate(todo, 1):
        if streak >= MAX_STREAK:
            print(f"连续 {streak} 只失败,停下,稍后重跑即可续传", flush=True)
            break
        ok = False
        for attempt in range(2):
            try:
                fetch(code, out_date)
                ok = True
                break
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:100]}"
                time.sleep(BACKOFF)
                try:
                    bs.logout()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    login()
                except Blacklisted as e2:
                    print(f"被 baostock 列入黑名单,停止,不要反复重试: {e2}", flush=True)
                    return 3
                except Exception:  # noqa: BLE001
                    pass
        time.sleep(PAUSE)
        if ok:
            streak = 0
        else:
            failed.append(code)
            streak += 1
            print(f"[FAIL] {code}: {err}", flush=True)
        if k % 50 == 0 or k == len(todo):
            el = time.time() - t0
            print(f"{k}/{len(todo)}  已用 {el / 60:.1f} 分钟  预计还需 {el / k * (len(todo) - k) / 60:.1f} 分钟  失败 {len(failed)}", flush=True)
    try:
        bs.logout()
    except Exception:  # noqa: BLE001
        pass
    done = sum(1 for c in uni["code"] if (OUT_BS / f"{c}.parquet").exists() and (OUT_ADJ / f"{c}.parquet").exists())
    print(f"完成:{done}/{len(uni)} 只", flush=True)
    return 0 if done == len(uni) else 1


if __name__ == "__main__":
    raise SystemExit(main())
