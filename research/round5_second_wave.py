"""第 2 步第五轮:龙头断板之后有没有"二波"?(只用测算期)

龙头的定义:连板到过 N 板(N = 4、5、6 及以上)的股票。断板日 = 连板结束、收盘没涨停的那天。
检验三种做法,净收益都扣 0.55% 成本:
  A. 断板后直接买:断板的下一个交易日开盘买,持有 3、5、10、20 天后收盘卖。
  B. 回调够深再买:断板后 15 天内,收盘价第一次比最高点跌掉 15% / 20% / 30% 时,下一个交易日开盘买,持有 5、10 天。
  C. 等二波启动再买:断板后 20 天内再次涨停(反包),下一个交易日开盘买(开盘涨停买不到),连板不破一直拿。

输出: docs/research/round5_second_wave.json
用法: python -m research.round5_second_wave
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from pipeline import config as C
from pipeline.db import connect
from research.models import load

COST = 2 * C.SLIPPAGE + 2 * C.COMMISSION + C.STAMP_DUTY_OLD
H = pd.Timestamp(C.HOLDOUT_START)


def summarize(name: str, d: pd.DataFrame, col: str) -> dict:
    d = d[d[col].notna()]
    r = {"做法": name, "样本数": int(len(d))}
    if len(d) == 0:
        return r
    r.update({"净收益%": round((d[col].mean() - COST) * 100, 2), "中位数%": round((d[col].median() - COST) * 100, 2),
              "赚钱比例%": round((d[col] > COST).mean() * 100, 1)})
    pos = 0
    for y in range(2016, 2023):
        v = d[d["year"] == y][col]
        if len(v) >= 10:
            r[str(y)] = round((v.mean() - COST) * 100, 2)
            pos += int(v.mean() > COST)
        else:
            r[str(y)] = None
    r["为正的年数"] = pos
    return r


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 320)
    pd.set_option("display.max_colwidth", 60)
    con = connect()
    ev = con.execute(f"""
        with x as (
            select date, code, eligible, is_limit_up, lag(streak) over w as peak,
                   lag(close * coalesce(hfq_factor, 1)) over w as peak_close
            from bars window w as (partition by code order by date))
        select date, code, peak, peak_close from x
        where eligible and not is_limit_up and peak >= 4 and date >= date '{C.RESEARCH_START}'
    """).df()
    bars = con.execute("""
        select date, code, open * coalesce(hfq_factor, 1) as ao, close * coalesce(hfq_factor, 1) as ac, open_at_limit
        from bars where code in (select unnest(?)) order by code, date
    """, [sorted(ev["code"].unique())]).df()
    con.close()
    bars["date"] = pd.to_datetime(bars["date"])
    ev["date"] = pd.to_datetime(ev["date"])
    by = {c: (g["date"].to_numpy(), g["ao"].to_numpy(), g["ac"].to_numpy(), g["open_at_limit"].to_numpy())
          for c, g in bars.groupby("code", sort=False)}

    rows = []
    for e in ev.itertuples():
        dates, ao, ac, ol = by[e.code]
        i = int(np.searchsorted(dates, np.datetime64(e.date)))
        r = {"code": e.code, "date": e.date, "year": e.date.year, "peak": int(e.peak)}

        def ret(buy_i: int, hold: int) -> float:
            j = buy_i + hold - 1  # 买入当天算第 1 天
            if j >= len(dates) or pd.Timestamp(dates[j]) >= H or ol[buy_i]:
                return np.nan
            return ac[j] / ao[buy_i] - 1

        if i + 1 < len(dates):
            for k in (3, 5, 10, 20):
                r[f"A_{k}"] = ret(i + 1, k)
            for dd in (0.15, 0.20, 0.30):
                hit = next((j for j in range(i, min(i + 15, len(dates) - 1)) if ac[j] / e.peak_close - 1 <= -dd), None)
                for k in (5, 10):
                    r[f"B_{int(dd * 100)}_{k}"] = ret(hit + 1, k) if hit is not None else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)

    out = []
    print(f"龙头断板事件(到过 4 板及以上): {len(t)} 次")
    for lab, d in (("≥4 板", t), ("≥5 板", t[t.peak >= 5]), ("≥6 板", t[t.peak >= 6])):
        for k in (3, 5, 10, 20):
            out.append(summarize(f"A 断板次日开盘买,持有 {k} 天 | {lab}", d, f"A_{k}"))
    for lab, d in (("≥4 板", t), ("≥6 板", t[t.peak >= 6])):
        for dd in (15, 20, 30):
            for k in (5, 10):
                out.append(summarize(f"B 回调 {dd}% 后买,持有 {k} 天 | {lab}", d, f"B_{dd}_{k}"))

    # C:二波启动(反包板),直接用涨停样本表
    f, _ = load()
    f = f[f["buyable"]]
    for lab, cond in (("近 20 天到过 ≥4 板", f["peak20"] >= 4), ("近 20 天到过 ≥5 板", f["peak20"] >= 5), ("近 20 天到过 ≥6 板", f["peak20"] >= 6)):
        d = f[cond & (f["streak"] == 1)]
        out.append(summarize(f"C 断板后再涨停,次日开盘买,连板不破一直拿 | {lab}", d, "ret_hold"))
        d2 = f[cond & (f["streak"] == 2)]
        out.append(summarize(f"C 二波走出 2 连板后再买 | {lab}", d2, "ret_hold"))

    print(pd.DataFrame(out).to_string(index=False))
    (C.ROOT / "docs" / "research" / "round5_second_wave.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
