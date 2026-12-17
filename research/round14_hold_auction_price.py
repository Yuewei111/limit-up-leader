"""第 2 步第十四轮:低位两连板,之后回踩不破第三天的竞价(开盘)价,当作行情启动来买。(只用测算期 2016 至 2022 年)

思路:这不是打龙头,而是把低位的两连板看成一段行情的开始。
第三天的开盘价是两连板之后第一个由市场自由定出来的价格;之后几天回落但守住这个价,说明资金没走,可以买。
因为赌的是一段行情,持有时间放长,并且用"跌破这个价就走"当止损。

事件:连到两板、第三天没有继续涨停。支撑价 = 第三天的开盘价。
事先定好的定义:
  低位   L1 首板前比一年高点低 30% 以上 / L2 此前 60 日涨幅 ≤ 10% / L0 不限
  买入(都是当天尾盘买)
    守住@k    第 k 天收盘时,第三天以来的最低价从没跌破支撑价(k = 4、5、6、8)
    回踩守住@k 同上,并且期间最低价回到过支撑价上方 3% 以内(真的踩过)
    首次回踩   第 4 到 10 天里,第一次出现"最低价回到支撑价上方 2% 以内、收盘仍在支撑价之上"的那天
  卖出
    拿 10 天 / 拿 20 天
    破 10 日线:收盘价跌破 10 日均线就卖,最多 40 天
    破支撑:收盘价跌破支撑价就卖,否则拿满 20 天
成本 0.55%。

输出: docs/research/round14_hold_auction_price.json
用法: python -m research.round14_hold_auction_price
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from pipeline import config as C
from pipeline.db import connect
from research.round12_two_board_confirm import COST, H, portfolio

EXITS = ["拿 10 天", "拿 20 天", "破 10 日线(最多 40 天)", "破支撑价(最多 20 天)"]


def exit_idx(kind: int, i: int, ac, ma10, down, support: float, n: int) -> int | None:
    last = n - 1
    if kind == 0:
        j = i + 10
    elif kind == 1:
        j = i + 20
    elif kind == 2:
        j = next((k for k in range(i + 1, min(i + 40, last) + 1) if ac[k] < ma10[k]), i + 40)
    else:
        j = next((k for k in range(i + 1, min(i + 20, last) + 1) if ac[k] < support), i + 20)
    while j < n and down[j]:
        j += 1
    return j if j < n else None


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    con = connect()
    con.execute(f"set temp_directory = '{(C.DATA / 'duck_tmp').as_posix()}'; set memory_limit = '1400MB'; set threads = 2")
    ev = con.execute(f"""
        with x as (
            select date, code, eligible, is_limit_up, lag(streak) over w as prev_streak,
                   close * coalesce(hfq_factor, 1) as ac
            from bars window w as (partition by code order by date)
        ), y as (
            select *, ac / max(ac) over (partition by code order by date rows between 249 preceding and current row) as pos250,
                   ac / lag(ac, 60) over (partition by code order by date) - 1 as ret60
            from x
        ), z as (
            select *, lag(pos250, 3) over (partition by code order by date) as pos250_pre,
                   lag(ret60, 3) over (partition by code order by date) as ret60_pre
            from y
        )
        select date as day3, code, pos250_pre, ret60_pre from z
        where prev_streak = 2 and not is_limit_up and eligible and date >= date '{C.RESEARCH_START}'
    """).df()
    bars = con.execute("""
        select date, code, open * coalesce(hfq_factor, 1) as ao, close * coalesce(hfq_factor, 1) as ac,
               low * coalesce(hfq_factor, 1) as al, is_limit_up, is_limit_down
        from bars where code in (select unnest(?)) order by code, date
    """, [sorted(ev["code"].unique())]).df()
    cal = [pd.Timestamp(d) for (d,) in con.execute(f"select date from market where date >= date '{C.RESEARCH_START}' order by date").fetchall()]
    con.close()

    by = {}
    for c, g in bars.groupby("code", sort=False):
        ac = g["ac"].to_numpy()
        by[c] = (g["date"].to_numpy().astype("datetime64[D]"), g["ao"].to_numpy(), ac, pd.Series(ac).rolling(10).mean().to_numpy(),
                 g["al"].to_numpy(), g["is_limit_up"].to_numpy(), g["is_limit_down"].to_numpy())

    recs, gaps, held = [], [], {k: 0 for k in (4, 5, 6, 8, 10, 15)}
    for e in ev.itertuples():
        dates, ao, ac, ma10, al, up, down = by[e.code]
        i3 = int(np.searchsorted(dates, np.datetime64(e.day3, "D")))
        n = len(dates)
        support = ao[i3]
        b2 = ac[i3 - 1]
        lows = {"L1 比一年高点低 30%": e.pos250_pre <= 0.70, "L2 60 日涨幅 ≤ 10%": e.ret60_pre <= 0.10, "L0 不限": True}
        gaps.append(support / b2 - 1)
        # "后面"指第四天起:第三天当天盘中低于自己的开盘价很常见,不算破
        for k in held:
            it = i3 + k - 3
            if it < n and al[i3 + 1:it + 1].min() >= support:
                held[k] += 1

        entries = []  # (名称, 买入行)
        for k in (4, 5, 6, 8):
            it = i3 + k - 3
            if it >= n or up[it]:
                continue
            m = al[i3 + 1:it + 1].min()
            if m >= support:
                entries.append((f"守住@第 {k} 天", it))
                if m <= support * 1.03:
                    entries.append((f"回踩守住@第 {k} 天", it))
        for it in range(i3 + 1, min(i3 + 8, n)):  # 第 4 到 10 天
            if al[i3 + 1:it + 1].min() < support:
                break  # 已经破过支撑,这个事件作废
            if al[it] <= support * 1.02 and ac[it] >= support and not up[it]:
                entries.append(("首次回踩", it))
                break

        for name, it in entries:
            buy = ac[it]
            for xk, xn in enumerate(EXITS):
                j = exit_idx(xk, it, ac, ma10, down, support, n)
                if j is None or dates[j] >= H:
                    continue
                for ln, ok in lows.items():
                    if ok:
                        recs.append((e.code, ln, name, xn, pd.Timestamp(dates[it]), pd.Timestamp(dates[j]), ac[j] / buy - 1, j - it,
                                     support / b2 - 1))
    r = pd.DataFrame(recs, columns=["code", "low", "entry", "exit", "buy_date", "sell_date", "ret", "days", "gap3"])
    r["year"] = r["buy_date"].dt.year

    print(f"事件:两连板且第三天没涨停,共 {len(ev)} 次。第三天开盘价相对第二板收盘价平均 {np.mean(gaps) * 100:+.1f}%")
    print("第四天起到第 k 天为止,最低价从没跌破第三天开盘价的比例:", {k: f"{v / len(ev) * 100:.0f}%" for k, v in held.items()})

    rows = []
    for (ln, en, xn), d in r.groupby(["low", "entry", "exit"]):
        if len(d) < 30:
            continue
        ym = d.groupby("year")["ret"].mean() - COST
        rows.append({"低位": ln, "买入": en, "卖出": xn, "笔数": len(d), "净收益%": round((d["ret"].mean() - COST) * 100, 2),
                     "中位数%": round((d["ret"].median() - COST) * 100, 2), "胜率%": round((d["ret"] > COST).mean() * 100, 1),
                     "平均持有天数": round(d["days"].mean(), 1), "为正年数": int((ym > 0).sum()),
                     **{str(y): round(v * 100, 1) for y, v in ym.items()}})
    t = pd.DataFrame(rows).sort_values("净收益%", ascending=False)
    print(f"\n共 {len(t)} 种组合。净收益为正 {int((t['净收益%'] > 0).sum())} 种;7 年里 ≥5 年为正 {int((t['为正年数'] >= 5).sum())} 种。前 15 和后 5:")
    print(t.head(15).to_string(index=False))
    print(t.tail(5).to_string(index=False))

    print("\n同一个卖法(破支撑价),各种买入的对比(低位 L2):")
    print(t[(t["低位"].str.startswith("L2")) & (t["卖出"] == EXITS[3])].sort_values("买入").to_string(index=False))

    ports = []
    for _, row in t.head(6).iterrows():
        d = r[(r["low"] == row["低位"]) & (r["entry"] == row["买入"]) & (r["exit"] == row["卖出"])]
        ports.append({k: row[k] for k in ("低位", "买入", "卖出")} | portfolio(d, cal))
    print("\n净收益最高的 6 种,放进每只 20%、最多 5 只的账户:")
    print(pd.DataFrame(ports).to_string(index=False))

    (C.ROOT / "docs" / "research" / "round14_hold_auction_price.json").write_text(json.dumps(
        {"events": int(len(ev)), "held_share": {str(k): round(v / len(ev) * 100, 1) for k, v in held.items()},
         "combos": t.to_dict("records"), "portfolios": ports}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
