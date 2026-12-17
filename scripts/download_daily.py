"""第 1 步:下载沪深主板全部股票的不复权日线(baostock),每只股票单独落盘。

- 范围:沪市 60 开头、深市 00 开头,含已退市股票(避免幸存者偏差)。
- 起点 2015-01-01:比测算期早一年,给"此前累计涨幅""上市满一年"等指标留回看窗口。
- 断点续传:已有 parquet 的股票跳过;失败的记到 failed.txt,重跑时自动再试。
- 这里下载全部日期;回测期隔离(2023 年以后默认读不到)在读取层做,不在下载层做。

用法:
  python scripts/download_daily.py            全量(可随时中断后重跑)
  python scripts/download_daily.py --limit 3  只下前 3 只,试跑用
"""
from __future__ import annotations

import argparse
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

import baostock as bs
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "daily_raw"
START = "2015-01-01"
SOCKET_TIMEOUT = 45       # 秒
MAX_CONSECUTIVE_FAILS = 8  # 连续失败这么多只就停下,多半是服务器不可用,硬跑没有意义
FIELDS = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,isST"
NUMERIC = ["open", "high", "low", "close", "preclose", "volume", "amount", "turn", "pctChg"]


def q(rs) -> pd.DataFrame:
    if rs.error_code != "0":
        raise RuntimeError(f"{rs.error_code} {rs.error_msg}")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    # 翻页中途出错时 next() 只是返回 False,不检查就会把半截数据当成完整的
    if rs.error_code != "0":
        raise RuntimeError(f"翻页中断 {rs.error_code} {rs.error_msg}")
    return pd.DataFrame(rows, columns=rs.fields)


def is_complete(last_date: str, out_date: str, end: str) -> bool:
    """日线是否下全:在市股票(含停牌,baostock 停牌日也有行)最后一行应接近今天;退市股应接近退市日。"""
    target = out_date or end
    return pd.Timestamp(last_date) >= pd.Timestamp(target) - pd.Timedelta(days=12)


def login() -> None:
    socket.setdefaulttimeout(SOCKET_TIMEOUT)  # 登录时新建的连接也要有超时,否则会卡在登录这一步
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"登录失败 {lg.error_msg}")
    # baostock 的 socket 默认没有超时,服务器不回应时会永远卡住
    import baostock.common.context as ctx
    ctx.default_socket.settimeout(SOCKET_TIMEOUT)


def universe() -> pd.DataFrame:
    cache = DATA / "stock_basic.csv"
    if cache.exists():  # 股票列表下过一次就复用,少一次容易超时的查询;要刷新就删掉这个文件
        basic = pd.read_csv(cache, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    else:
        basic = q(bs.query_stock_basic())
        DATA.mkdir(parents=True, exist_ok=True)
        basic.to_csv(cache, index=False, encoding="utf-8-sig")
    m = basic[(basic["type"] == "1") & basic["code"].str.match(r"^(sh\.60|sz\.00)")]
    # 2015 年以前就退市的,和本项目的时间范围没有交集
    m = m[(m["outDate"] == "") | (m["outDate"] >= START)]
    return m.sort_values("code").reset_index(drop=True)


def fetch(code: str, end: str) -> pd.DataFrame:
    last: Exception | None = None
    for i in range(2):
        try:
            return q(bs.query_history_k_data_plus(code, FIELDS, start_date=START, end_date=end,
                                                  frequency="d", adjustflag="3"))  # 3 = 不复权
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 * (i + 1))
            try:  # 连接断了就重新登录
                bs.logout()
            except Exception:  # noqa: BLE001
                pass
            try:
                login()
            except Exception as e2:  # noqa: BLE001
                last = e2
    raise RuntimeError(f"{type(last).__name__}: {last}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shard")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    try:
        login()
        uni = universe()
    except Exception as e:  # noqa: BLE001
        print(f"取股票列表失败,baostock 可能暂时不可用: {type(e).__name__}: {e}")
        return 2
    end = datetime.now().strftime("%Y-%m-%d")
    codes = list(uni["code"])
    if args.limit:
        codes = codes[: args.limit]
    if args.shard:  # "i/n":只下第 i 份(从 0 起),用于开几个进程并行
        si, sn = (int(x) for x in args.shard.split("/"))
        codes = codes[si::sn]
    out_date = dict(zip(uni["code"], uni["outDate"]))
    # 先清掉以前下到一半就被当成完整的文件
    for c in codes:
        p = OUT / f"{c}.parquet"
        if p.exists():
            d = pd.read_parquet(p, columns=["date"])
            if d.empty or not is_complete(d["date"].iloc[-1], out_date[c], end):
                print(f"[不完整,重下] {c} 最后一行 {d['date'].iloc[-1] if len(d) else '无'}")
                p.unlink()
    todo = [c for c in codes if not (OUT / f"{c}.parquet").exists()]
    print(f"主板股票 {len(uni)} 只(含退市),本次目标 {len(codes)} 只,待下载 {len(todo)} 只,截止 {end}")

    failed: list[str] = []
    streak = 0
    t0 = time.time()
    for i, code in enumerate(todo, 1):
        if streak >= MAX_CONSECUTIVE_FAILS:
            print(f"连续 {streak} 只失败,停止。已下载的不受影响,稍后重跑即可续传。")
            break
        try:
            df = fetch(code, end)
            if df.empty or not is_complete(df["date"].iloc[-1], out_date[code], end):
                raise RuntimeError(f"数据不完整,最后一行 {df['date'].iloc[-1] if len(df) else '无'}")
            for c in NUMERIC:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            tmp = OUT / f"{code}.parquet.tmp"
            df.to_parquet(tmp, index=False)
            tmp.replace(OUT / f"{code}.parquet")  # 写完再改名,中断不会留下半截文件
            streak = 0
        except Exception as e:  # noqa: BLE001
            failed.append(code)
            streak += 1
            print(f"[FAIL] {code}: {e}")
        if i % 50 == 0 or i == len(todo):
            el = time.time() - t0
            print(f"{i}/{len(todo)}  已用 {el / 60:.1f} 分钟  预计还需 {el / i * (len(todo) - i) / 60:.1f} 分钟  失败 {len(failed)}")
        time.sleep(0.05)

    tag = args.shard.replace("/", "of") if args.shard else "all"
    (DATA / f"failed_{tag}.txt").write_text("\n".join(failed), encoding="utf-8")
    bs.logout()
    done = sum(1 for c in codes if (OUT / f"{c}.parquet").exists())
    print(f"完成:{done}/{len(codes)} 只已落盘,失败 {len(failed)} 只")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
