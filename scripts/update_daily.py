"""增量更新:把已有的数据补到今天(只补新的日子,不重下全部历史)。

原来的下载脚本是"已有文件就跳过",没法续到新日期,所以另写这一个。每个来源单独跑,可以开几个进程并行:
  python scripts/update_daily.py --source em       东方财富不复权日线(data/daily_em,建库用的主行情)
  python scripts/update_daily.py --source bs       baostock 日线(data/daily_raw,前收盘价和 ST 标记)
  python scripts/update_daily.py --source factor   新浪后复权因子(data/factor_sina,整份重下,新的除权日才会进来)
  python scripts/update_daily.py --source basic    股票列表(data/stock_basic.csv,新上市和退市)
  python scripts/update_daily.py --source index    指数(data/hs300.csv、data/index_pub/)

规则:
- 只追加比文件里最后一天更新的行;同一天已经有的不改。写完临时文件再改名,中断不会留下半截文件。
- 当天的数据只在北京时间 15:30 之后才补,避免把盘中数据当成收盘数据。
- 新行的列类型和旧文件保持一致,建库时才能一起读。
"""
from __future__ import annotations

import argparse
import socket
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BJ = timezone(timedelta(hours=8))


def end_day() -> str:
    """能补到哪一天:北京时间 15:30 以后可以补当天,否则只补到昨天。"""
    now = datetime.now(BJ)
    d = now.date() if now.hour * 60 + now.minute >= 15 * 60 + 30 else now.date() - timedelta(days=1)
    return d.isoformat()


LIMIT = 0     # 试跑时只处理前几只
SHARD = None  # (i, n):只处理第 i 份(从 0 起),开几个进程并行时用
ONLY: list[str] | None = None


def universe() -> list[str]:
    basic = pd.read_csv(DATA / "stock_basic.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    m = basic[(basic["type"] == "1") & basic["code"].str.match(r"^(sh\.60|sz\.00)")]
    m = m[(m["outDate"] == "") | (m["outDate"] >= "2015-01-01")]
    codes = sorted(m["code"])
    if ONLY is not None:
        codes = [c for c in codes if c in ONLY]
    if SHARD:
        codes = codes[SHARD[0]::SHARD[1]]
    return codes[:LIMIT] if LIMIT else codes


def exdate_codes(since: str) -> list[str]:
    """从已经补好的 baostock 日线里找出 since 之后有除权除息的股票(前收盘价不等于前一天收盘价)。
    只有这些股票的复权因子会变,其余的不用重下。"""
    out = []
    for p in (DATA / "daily_raw").glob("*.parquet"):
        d = pd.read_parquet(p, columns=["date", "close", "preclose", "tradestatus"])
        d = d[d["tradestatus"].astype(str) == "1"]
        d = d.assign(prev=d["close"].shift(1))
        x = d[pd.to_datetime(d["date"]) > pd.Timestamp(since)]
        if ((x["preclose"] - x["prev"]).abs() > 0.0051).any():
            out.append(p.stem)
    return sorted(out)


def save(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def match_types(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    new = new[list(old.columns)].copy()
    for c in old.columns:
        s = old[c].dropna()
        if len(s) and isinstance(s.iloc[0], date) and not isinstance(s.iloc[0], datetime):
            new[c] = pd.to_datetime(new[c]).dt.date
        elif pd.api.types.is_integer_dtype(old[c].dtype):
            # 停牌日 baostock 的成交量是空的,旧文件里同样的日子存的是 0
            new[c] = pd.to_numeric(new[c], errors="coerce").fillna(0).round().astype(old[c].dtype)
        elif pd.api.types.is_float_dtype(old[c].dtype):
            new[c] = pd.to_numeric(new[c], errors="coerce").astype(old[c].dtype)
        else:
            new[c] = new[c].astype(str).astype(old[c].dtype)
    return new


def run_loop(items: list, one, label: str, pause: float, cool_down: int) -> int:
    """逐个处理,连续失败就休息(多半是被限流)。返回失败个数。"""
    failed, streak, cools, i, added = [], 0, 0, 0, 0
    tries: dict = {}
    t0 = time.time()
    while i < len(items):
        it = items[i]
        try:
            added += one(it)
            streak = 0
            i += 1
        except Exception as e:  # noqa: BLE001
            tries[it] = tries.get(it, 0) + 1
            streak += 1
            if streak >= 3 and cools < 30:
                cools += 1
                print(f"[{label}] 连续失败,休息 {cool_down} 秒(第 {cools} 次)  {datetime.now():%H:%M:%S}  最近的错误:{str(e)[:80]}", flush=True)
                time.sleep(cool_down)
                streak = 0
                continue
            if tries[it] >= 3:
                failed.append(it)
                print(f"[{label}] [FAIL] {it}: {type(e).__name__}: {str(e)[:100]}", flush=True)
                i += 1
            else:
                time.sleep(3)
            continue
        if i % 200 == 0 or i == len(items):
            el = time.time() - t0
            print(f"[{label}] {i}/{len(items)}  新增行 {added}  已用 {el / 60:.1f} 分钟  预计还需 {el / i * (len(items) - i) / 60:.1f} 分钟  失败 {len(failed)}", flush=True)
        time.sleep(pause)
    (DATA / f"update_failed_{label}.txt").write_text("\n".join(failed), encoding="utf-8")
    print(f"[{label}] 完成:共 {len(items)} 个,新增行 {added},失败 {len(failed)}", flush=True)
    return len(failed)


def update_em(end: str) -> int:
    import akshare as ak
    out = DATA / "daily_em"

    def one(code: str) -> int:
        c6 = code.split(".")[1]
        p = out / f"{c6}.parquet"
        if not p.exists():
            return 0                      # 原来就没有的(东财返回空的那几只),这里也不补
        old = pd.read_parquet(p)
        last = pd.Timestamp(max(old["日期"]))
        if last >= pd.Timestamp(end):
            return 0
        start = (last + timedelta(days=1)).strftime("%Y%m%d")
        new = ak.stock_zh_a_hist(symbol=c6, period="daily", start_date=start, end_date=end.replace("-", ""), adjust="")
        if new is None or new.empty:
            return 0                      # 停牌或已退市
        new = match_types(new, old)
        new = new[pd.to_datetime(new["日期"]) > last]
        if new.empty:
            return 0
        save(pd.concat([old, new], ignore_index=True), p)
        return len(new)

    return run_loop(universe(), one, "em", pause=0.6, cool_down=300)


def update_bs(end: str) -> int:
    import baostock as bs
    out = DATA / "daily_raw"
    fields = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,isST"

    def login() -> None:
        socket.setdefaulttimeout(45)
        lg = bs.login()
        if lg.error_code != "0":
            raise RuntimeError(f"登录失败 {lg.error_msg}")
        import baostock.common.context as ctx
        ctx.default_socket.settimeout(45)

    login()

    def one(code: str) -> int:
        p = out / f"{code}.parquet"
        if not p.exists():
            return 0
        old = pd.read_parquet(p)
        last = pd.Timestamp(old["date"].max())
        if last >= pd.Timestamp(end):
            return 0
        start = (last + timedelta(days=1)).strftime("%Y-%m-%d")
        try:
            rs = bs.query_history_k_data_plus(code, fields, start_date=start, end_date=end, frequency="d", adjustflag="3")
            if rs.error_code != "0":
                raise RuntimeError(f"{rs.error_code} {rs.error_msg}")
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            if rs.error_code != "0":
                raise RuntimeError(f"翻页中断 {rs.error_code} {rs.error_msg}")
        except Exception:
            try:
                bs.logout()
            except Exception:  # noqa: BLE001
                pass
            login()
            raise
        if not rows:
            return 0
        new = match_types(pd.DataFrame(rows, columns=rs.fields), old)
        new = new[pd.to_datetime(new["date"]) > last]
        if new.empty:
            return 0
        save(pd.concat([old, new], ignore_index=True), p)
        return len(new)

    n = run_loop(universe(), one, "bs", pause=0.02, cool_down=120)
    bs.logout()
    return n


def update_em_from_bs(end: str) -> int:
    """东财限流时的替代:用已经补好的 baostock 日线,按东财的格式补进 data/daily_em。

    两边字段的对应(用 2026-11-09、11-10 的重叠数据核对过):
      成交量(手)= volume(股)÷ 100;涨跌额 = 收盘 − 前收盘;涨跌幅 = pctChg;振幅 = (最高 − 最低)÷ 前收盘 × 100;换手率 = turn
    baostock 停牌日也有一行(tradestatus = 0、成交量 0),东财没有,所以只取 tradestatus = 1 的行。
    补了哪些日子记在 data/em_from_bs.json,以后东财恢复了可以用真数据核对或替换。
    """
    import json
    out = DATA / "daily_em"
    log: dict[str, list[str]] = {}

    def one(code: str) -> int:
        c6 = code.split(".")[1]
        p, pb = out / f"{c6}.parquet", DATA / "daily_raw" / f"{code}.parquet"
        if not p.exists() or not pb.exists():
            return 0
        old = pd.read_parquet(p)
        last = pd.Timestamp(max(old["日期"]))
        b = pd.read_parquet(pb)
        b = b[(pd.to_datetime(b["date"]) > last) & (pd.to_datetime(b["date"]) <= pd.Timestamp(end)) & (b["tradestatus"].astype(str) == "1")]
        if b.empty:
            return 0
        new = pd.DataFrame({"日期": b["date"], "股票代码": c6, "开盘": b["open"], "收盘": b["close"], "最高": b["high"], "最低": b["low"],
                            "成交量": (b["volume"] / 100).round(), "成交额": b["amount"],
                            "振幅": ((b["high"] - b["low"]) / b["preclose"] * 100).round(2), "涨跌幅": b["pctChg"].round(2),
                            "涨跌额": (b["close"] - b["preclose"]).round(2), "换手率": b["turn"].round(2)})
        new = match_types(new, old)
        save(pd.concat([old, new], ignore_index=True), p)
        log[c6] = [str(x) for x in b["date"]]
        return len(new)

    n = run_loop(universe(), one, "em_from_bs", pause=0.0, cool_down=1)
    path = DATA / "em_from_bs.json"
    prev = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for k, v in log.items():
        prev[k] = sorted(set(prev.get(k, [])) | set(v))
    path.write_text(json.dumps(prev, ensure_ascii=False), encoding="utf-8")
    return n


def update_factor(_: str) -> int:
    import akshare as ak
    out = DATA / "factor_sina"

    def one(code: str) -> int:
        c6 = code.split(".")[1]
        p = out / f"{c6}.parquet"
        f = ak.stock_zh_a_daily(symbol=code.replace(".", ""), adjust="hfq-factor")
        f = pd.DataFrame({"code": c6, "date": pd.to_datetime(f["date"]).dt.date, "hfq_factor": pd.to_numeric(f["hfq_factor"])})
        if f.empty or f["hfq_factor"].isna().any() or (f["hfq_factor"] <= 0).any():
            raise ValueError("因子为空或非正")
        n_old = 0
        if p.exists():
            old = pd.read_parquet(p)
            n_old = len(old)
            # 新下的必须包含旧文件里的全部除权日,而且因子不变;否则宁可不动旧文件
            m = old.merge(f, on="date", how="left", suffixes=("", "_n"))
            if m["hfq_factor_n"].isna().any() or (abs(m["hfq_factor"] - m["hfq_factor_n"]) > 1e-9).any():
                raise ValueError("新下的因子和旧文件对不上,不覆盖")
            if len(f) == len(old):
                return 0
            f = match_types(f, old)
        save(f, p)
        return len(f) - n_old

    return run_loop(universe(), one, "factor", pause=0.4, cool_down=300)


def update_basic(_: str) -> int:
    import baostock as bs
    socket.setdefaulttimeout(45)
    bs.login()
    import baostock.common.context as ctx
    ctx.default_socket.settimeout(45)   # 不设超时的话,服务器不回应会一直卡住
    rs = bs.query_stock_basic()
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    bs.logout()
    df = pd.DataFrame(rows, columns=rs.fields)
    if len(df) < 8000:
        raise SystemExit(f"股票列表只有 {len(df)} 行,不正常,不覆盖旧文件")
    old = pd.read_csv(DATA / "stock_basic.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.to_csv(DATA / "stock_basic.csv", index=False, encoding="utf-8-sig")
    print(f"股票列表 {len(old)} 行 → {len(df)} 行")
    return 0


def update_index(_: str) -> int:
    import akshare as ak
    targets = {DATA / "hs300.csv": "sh000300", DATA / "index_pub" / "sh000300.parquet": "sh000300",
               DATA / "index_pub" / "sh000852.parquet": "sh000852", DATA / "index_pub" / "sh000905.parquet": "sh000905"}
    for path, sym in targets.items():
        new = ak.stock_zh_index_daily(symbol=sym)
        old = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
        last = pd.Timestamp(max(old["date"]))
        new = new[pd.to_datetime(new["date"]) > last]
        if new.empty:
            print(f"{path.name}:没有新的行(最后一天 {last.date()})")
            continue
        if path.suffix == ".csv":
            new = new[list(old.columns)].copy()
            new["date"] = pd.to_datetime(new["date"]).dt.strftime("%Y-%m-%d")
            pd.concat([old, new], ignore_index=True).to_csv(path, index=False)
        else:
            save(pd.concat([old, match_types(new, old)], ignore_index=True), path)
        print(f"{path.name}:新增 {len(new)} 行,到 {pd.Timestamp(max(new['date'])).date()}")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["em", "em_from_bs", "bs", "factor", "basic", "index"])
    ap.add_argument("--limit", type=int, default=0, help="试跑:只处理前几只")
    ap.add_argument("--shard", default="", help="i/n:只处理第 i 份(从 0 起)")
    ap.add_argument("--end", default="", help="补到这一天为止(所有股票统一截止,避免有的补了当天、有的没补)")
    ap.add_argument("--exdates-since", default="", help="factor 专用:只重下这一天之后有除权除息的股票")
    a = ap.parse_args()
    global LIMIT, SHARD, ONLY
    LIMIT = a.limit
    if a.shard:
        SHARD = tuple(int(x) for x in a.shard.split("/"))
    if a.exdates_since:
        ONLY = exdate_codes(a.exdates_since)
        print(f"{a.exdates_since} 之后有除权除息的股票 {len(ONLY)} 只:{' '.join(ONLY[:30])}{' …' if len(ONLY) > 30 else ''}", flush=True)
    end = a.end or end_day()
    print(f"[{a.source}] 补到 {end}  开始 {datetime.now():%H:%M:%S}", flush=True)
    fn = {"em": update_em, "em_from_bs": update_em_from_bs, "bs": update_bs, "factor": update_factor, "basic": update_basic,
          "index": update_index}[a.source]
    return 1 if fn(end) else 0


if __name__ == "__main__":
    raise SystemExit(main())
