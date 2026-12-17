"""第 2 步第十二轮:低位两连板,第三天看承接,承接好再买。(只用测算期 2016 至 2022 年)

思路:不追涨停,而是等两连板之后的第三天。第三天没有继续涨停、但也没有跌下去(承接好),说明有人接盘,再买进。
这时候股票没封在涨停价上,买得到。

事先定好的定义(不看结果再改):
  低位(看首板前一天)
    L1  股价比一年内最高点低 30% 以上
    L2  此前 60 个交易日涨幅不超过 10%
    L0  不限(对照)
  第三天的承接(第三天没有涨停)
    A   收红:收盘价不低于前一天收盘价
    B   强承接:全天最低没跌破前收盘的 −3%,且收红
    C   探底回升:盘中跌破过前收盘,但收盘涨 3% 以上,且收在当天振幅的上半区
    X   承接差(对照):收盘跌 3% 以上
    ALL 第三天没涨停的全部(对照)
  买点
    尾盘  第三天收盘价买(承接情况在收盘前基本看得出来)
    次日  第四天开盘价买(开盘涨停买不到)
  卖点
    E1  拿 5 个交易日,收盘卖
    E2  收盘价比买入价跌 7% 就卖;否则拿满 10 个交易日卖
    E3  收盘价跌破 5 日均线就卖;最多拿 20 个交易日
    卖出那天如果收盘封死跌停,顺延到下一个交易日。买入当天不能卖。
成本 0.55%(一买一卖)。

输出: docs/research/round12_two_board_confirm.json
用法: python -m research.round12_two_board_confirm
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from pipeline import config as C
from pipeline.db import connect

COST = 2 * C.SLIPPAGE + 2 * C.COMMISSION + C.STAMP_DUTY_OLD
H = np.datetime64(C.HOLDOUT_START)
LOWS = {"L1 比一年高点低 30% 以上": lambda e: e["pos250_pre"] <= 0.70, "L2 此前 60 日涨幅 ≤ 10%": lambda e: e["ret60_pre"] <= 0.10,
        "L0 不限": lambda e: e["ret1"].notna()}
CONFIRMS = {"A 收红": lambda e: e["ret1"] >= 0, "B 强承接": lambda e: (e["low_ret"] >= -0.03) & (e["ret1"] >= 0),
            "C 探底回升": lambda e: (e["low_ret"] < 0) & (e["ret1"] >= 0.03) & (e["close_pos"] >= 0.5),
            "X 承接差(对照)": lambda e: e["ret1"] <= -0.03, "ALL 全部(对照)": lambda e: e["ret1"].notna()}
EXITS = ["E1 拿 5 天", "E2 止损 7% 或 10 天", "E3 破 5 日线或 20 天"]


def exit_index(kind: int, i: int, buy: float, ac, ma5, down, n: int) -> int | None:
    """返回卖出那一行的下标(收盘卖)。i 是买入那一行;买入当天不能卖。"""
    j = None
    if kind == 0:
        j = i + 5
    elif kind == 1:
        j = next((k for k in range(i + 1, min(i + 10, n - 1) + 1) if ac[k] / buy - 1 <= -0.07), i + 10)
    else:
        j = next((k for k in range(i + 1, min(i + 20, n - 1) + 1) if ac[k] < ma5[k]), i + 20)
    while j < n and down[j]:  # 封死跌停卖不掉,顺延
        j += 1
    return j if j < n else None


def portfolio(tr: pd.DataFrame, cal: list) -> dict:
    """每只 20%、最多 5 只的简单账户:按买入日先后进场,没空位就跳过。"""
    tr = tr.sort_values(["buy_date", "code"])
    by_buy = {d: g for d, g in tr.groupby("buy_date")}
    cash, open_pos, eq, curve, taken = 1.0, [], 1.0, [], 0
    for d in cal:
        for p in [p for p in open_pos if p["sell_date"] == d]:
            cash += p["stake"] * (1 + p["ret"] - COST)
            open_pos.remove(p)
        eq = cash + sum(p["stake"] for p in open_pos)
        if d in by_buy:
            for _, r in by_buy[d].iterrows():
                if len(open_pos) >= 5 or any(p["code"] == r["code"] for p in open_pos):
                    continue
                stake = min(0.2 * eq, cash)
                if stake <= 0:
                    continue
                cash -= stake
                open_pos.append({"code": r["code"], "stake": stake, "ret": r["ret"], "sell_date": r["sell_date"]})
                taken += 1
        curve.append((d, cash + sum(p["stake"] for p in open_pos)))
    c = pd.Series(dict(curve))
    yr = c.groupby(c.index.year).last()
    prev = [1.0] + yr.tolist()[:-1]
    years = {int(y): round((v / p - 1) * 100, 1) for (y, v), p in zip(yr.items(), prev)}
    return {"累计%": round((c.iloc[-1] - 1) * 100, 1), "最大回撤%": round((c / c.cummax() - 1).min() * 100, 1), "成交笔数": taken,
            "赚钱年数": sum(v > 0 for v in years.values()), **{str(k): v for k, v in years.items()}}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_colwidth", 40)
    con = connect()
    con.execute(f"set temp_directory = '{(C.DATA / 'duck_tmp').as_posix()}'; set memory_limit = '1400MB'; set threads = 2")
    ev = con.execute(f"""
        with x as (
            select date, code, eligible, is_limit_up, close / preclose - 1 as ret1, low / preclose - 1 as low_ret,
                   case when high > low then (close - low) / (high - low) end as close_pos,
                   lag(streak) over w as prev_streak,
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
        select date, code, ret1, low_ret, close_pos, pos250_pre, ret60_pre
        from z where prev_streak = 2 and not is_limit_up and eligible and date >= date '{C.RESEARCH_START}'
    """).df()
    n3 = con.execute(f"""
        with x as (select date, code, eligible, is_limit_up, lag(streak) over (partition by code order by date) as ps from bars)
        select count(*) filter (where is_limit_up), count(*) from x where ps = 2 and eligible and date >= date '{C.RESEARCH_START}'
    """).fetchone()
    bars = con.execute("""
        select date, code, open * coalesce(hfq_factor, 1) as ao, close * coalesce(hfq_factor, 1) as ac,
               open_at_limit, is_limit_down
        from bars where code in (select unnest(?)) order by code, date
    """, [sorted(ev["code"].unique())]).df()
    cal = [pd.Timestamp(d) for (d,) in con.execute(f"select date from market where date >= date '{C.RESEARCH_START}' order by date").fetchall()]
    con.close()
    print(f"两连板之后的第三天:共 {n3[1]} 次,其中继续涨停 {n3[0]} 次({n3[0] / n3[1] * 100:.0f}%),没涨停 {len(ev)} 次")

    by = {}
    for c, g in bars.groupby("code", sort=False):
        ac = g["ac"].to_numpy()
        ma5 = pd.Series(ac).rolling(5).mean().to_numpy()
        by[c] = (g["date"].to_numpy().astype("datetime64[D]"), g["ao"].to_numpy(), ac, ma5,
                 g["open_at_limit"].to_numpy(), g["is_limit_down"].to_numpy())

    # 每个事件、两种买点、三种卖点的收益
    recs = []
    for e in ev.itertuples():
        dates, ao, ac, ma5, ol, down = by[e.code]
        i = int(np.searchsorted(dates, np.datetime64(e.date, "D")))
        n = len(dates)
        for entry, bi, price_arr, ok in (("尾盘", i, ac, True), ("次日", i + 1, ao, i + 1 < n and not ol[min(i + 1, n - 1)])):
            if not ok or bi >= n:
                continue
            buy = price_arr[bi]
            for k, name in enumerate(EXITS):
                j = exit_index(k, bi, buy, ac, ma5, down, n)
                if j is None or dates[j] >= H:
                    continue
                recs.append((e.Index, entry, name, pd.Timestamp(dates[bi]), pd.Timestamp(dates[j]), ac[j] / buy - 1, j - bi))
    r = pd.DataFrame(recs, columns=["ev", "entry", "exit", "buy_date", "sell_date", "ret", "days"]).join(ev, on="ev")
    r["year"] = pd.to_datetime(r["date"]).dt.year

    rows = []
    for ln, lf in LOWS.items():
        for cn, cf in CONFIRMS.items():
            sub = r[lf(r) & cf(r)]
            for entry in ("尾盘", "次日"):
                for ex in EXITS:
                    d = sub[(sub["entry"] == entry) & (sub["exit"] == ex)]
                    if len(d) < 30:
                        continue
                    ym = d.groupby("year")["ret"].mean() - COST
                    rows.append({"低位": ln, "承接": cn, "买点": entry, "卖点": ex, "笔数": len(d),
                                 "净收益%": round((d["ret"].mean() - COST) * 100, 2), "中位数%": round((d["ret"].median() - COST) * 100, 2),
                                 "胜率%": round((d["ret"] > COST).mean() * 100, 1), "平均持有天数": round(d["days"].mean(), 1),
                                 "为正年数": int((ym > 0).sum()), **{str(y): round(v * 100, 1) for y, v in ym.items()}})
    t = pd.DataFrame(rows)
    print(f"\n共 {len(t)} 种组合。按净收益排序,前 15 和后 5:")
    ts = t.sort_values("净收益%", ascending=False)
    print(ts.head(15).to_string(index=False))
    print(ts.tail(5).to_string(index=False))
    print("\n净收益为正的组合数:", int((t["净收益%"] > 0).sum()), "/", len(t), ";7 年里 ≥5 年为正的组合数:", int((t["为正年数"] >= 5).sum()))

    print("\n按承接分组(低位 L1,尾盘买,拿 5 天):")
    print(t[(t["低位"].str.startswith("L1")) & (t["买点"] == "尾盘") & (t["卖点"] == EXITS[0])].to_string(index=False))

    # 把排在前面的几种放进有仓位限制的账户里
    ports = []
    for _, row in ts.head(6).iterrows():
        d = r[LOWS[row["低位"]](r) & CONFIRMS[row["承接"]](r) & (r["entry"] == row["买点"]) & (r["exit"] == row["卖点"])]
        ports.append({"低位": row["低位"], "承接": row["承接"], "买点": row["买点"], "卖点": row["卖点"], **portfolio(d, cal)})
    print("\n净收益最高的 6 种,放进每只 20%、最多 5 只的账户:")
    print(pd.DataFrame(ports).to_string(index=False))

    (C.ROOT / "docs" / "research" / "round12_two_board_confirm.json").write_text(json.dumps(
        {"third_day": {"total": int(n3[1]), "limit_up_again": int(n3[0]), "not_limit_up": int(len(ev))},
         "combos": rows, "portfolios": ports}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
