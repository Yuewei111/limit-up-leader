"""第 2 步第十三轮:两连板之后,第四、五、六天再买。(只用测算期 2016 至 2022 年)

接第十二轮。事件:连到两板、第三天没有继续涨停的股票。把买入时间往后推,并加上"确认"条件。

先看平均走势:两连板之后每一天的收盘价,相对第二板收盘价的平均涨跌。
再检验买入(定义事先定好):
  买入日    第 4、5、6 天(第二板是第 2 天)
  买点      当天开盘 / 当天尾盘
  确认条件  (开盘买的,看前一天收盘为止的情况;尾盘买的,看当天收盘为止的情况)
    无      不加条件
    站稳    收盘价不低于第二板的收盘价(两板的涨幅守住了)
    守首板  第三天以来最低价没跌破首板收盘价,且最近一天收红
    回调后转强  第三天以来至少有一天收跌,且最近一天涨 3% 以上
  低位      此前 60 日涨幅 ≤ 10% / 不限
  卖点      拿 5 天 / 跌破 5 日线就卖(最多 20 天)
成本 0.55%。

输出: docs/research/round13_two_board_later_entry.json
用法: python -m research.round13_two_board_later_entry
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from pipeline import config as C
from pipeline.db import connect
from research.round12_two_board_confirm import COST, H, exit_index, portfolio

EXITS = {"拿 5 天": 0, "破 5 日线或 20 天": 2}
CONDS = ["无", "站稳", "守首板", "回调后转强"]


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
            select *, ac / lag(ac, 60) over (partition by code order by date) - 1 as ret60 from x
        ), z as (
            select *, lag(ret60, 3) over (partition by code order by date) as ret60_pre from y
        )
        select date as day3, code, ret60_pre from z
        where prev_streak = 2 and not is_limit_up and eligible and date >= date '{C.RESEARCH_START}'
    """).df()
    bars = con.execute("""
        select date, code, open * coalesce(hfq_factor, 1) as ao, close * coalesce(hfq_factor, 1) as ac,
               low * coalesce(hfq_factor, 1) as al, close / preclose - 1 as ret1, open_at_limit, is_limit_up, is_limit_down
        from bars where code in (select unnest(?)) order by code, date
    """, [sorted(ev["code"].unique())]).df()
    cal = [pd.Timestamp(d) for (d,) in con.execute(f"select date from market where date >= date '{C.RESEARCH_START}' order by date").fetchall()]
    con.close()

    by = {}
    for c, g in bars.groupby("code", sort=False):
        ac = g["ac"].to_numpy()
        by[c] = (g["date"].to_numpy().astype("datetime64[D]"), g["ao"].to_numpy(), ac, pd.Series(ac).rolling(5).mean().to_numpy(),
                 g["al"].to_numpy(), g["ret1"].to_numpy(), g["open_at_limit"].to_numpy(), g["is_limit_up"].to_numpy(),
                 g["is_limit_down"].to_numpy())

    path = {k: [] for k in range(3, 16)}
    recs = []
    for e in ev.itertuples():
        dates, ao, ac, ma5, al, ret1, ol, up, down = by[e.code]
        i3 = int(np.searchsorted(dates, np.datetime64(e.day3, "D")))  # 第三天
        n = len(dates)
        b2, b1 = ac[i3 - 1], ac[i3 - 2]  # 第二板、首板的收盘价
        for k in range(3, 16):
            j = i3 + k - 3
            if j < n and dates[j] < H:
                path[k].append(ac[j] / b2 - 1)
        low = e.ret60_pre <= 0.10
        for day in (4, 5, 6):
            it = i3 + day - 3  # 买入日那一行
            if it >= n:
                continue
            for entry in ("开盘", "尾盘"):
                ref = it - 1 if entry == "开盘" else it  # 确认条件看到哪一行为止
                if entry == "开盘" and ol[it]:
                    continue  # 开盘涨停买不到
                if entry == "尾盘" and up[it]:
                    continue  # 收盘封在涨停,尾盘买不到
                seg_ret, seg_low = ret1[i3:ref + 1], al[i3:ref + 1]
                ok = {"无": True, "站稳": ac[ref] >= b2,
                      "守首板": seg_low.min() >= b1 and ret1[ref] > 0,
                      "回调后转强": (seg_ret[:-1] < 0).any() and ret1[ref] >= 0.03 if len(seg_ret) > 1 else False}
                buy = ao[it] if entry == "开盘" else ac[it]
                for xn, xk in EXITS.items():
                    j = exit_index(xk, it, buy, ac, ma5, down, n)
                    if j is None or dates[j] >= H:
                        continue
                    for cn in CONDS:
                        if ok[cn]:
                            recs.append((e.code, low, day, entry, cn, xn, pd.Timestamp(dates[it]), pd.Timestamp(dates[j]), ac[j] / buy - 1))
    r = pd.DataFrame(recs, columns=["code", "low", "day", "entry", "cond", "exit", "buy_date", "sell_date", "ret"])
    r["year"] = r["buy_date"].dt.year

    curve = [{"第几天": k, "相对第二板收盘价%": round(float(np.mean(v)) * 100, 2), "高于第二板收盘价的比例%": round(float((np.array(v) >= 0).mean()) * 100, 1)}
             for k, v in path.items()]
    print(f"事件:两连板且第三天没涨停,共 {len(ev)} 次。之后的平均走势:")
    print(pd.DataFrame(curve).to_string(index=False))

    rows = []
    for lowname, lf in (("60 日涨幅 ≤ 10%", r["low"]), ("不限", r["low"].notna())):
        for (day, entry, cn, xn), d in r[lf].groupby(["day", "entry", "cond", "exit"]):
            if len(d) < 30:
                continue
            ym = d.groupby("year")["ret"].mean() - COST
            rows.append({"低位": lowname, "买入日": f"第 {day} 天", "买点": entry, "确认": cn, "卖点": xn, "笔数": len(d),
                         "净收益%": round((d["ret"].mean() - COST) * 100, 2), "中位数%": round((d["ret"].median() - COST) * 100, 2),
                         "胜率%": round((d["ret"] > COST).mean() * 100, 1), "为正年数": int((ym > 0).sum()),
                         **{str(y): round(v * 100, 1) for y, v in ym.items()}})
    t = pd.DataFrame(rows).sort_values("净收益%", ascending=False)
    print(f"\n共 {len(t)} 种组合。净收益为正 {int((t['净收益%'] > 0).sum())} 种;7 年里 ≥5 年为正 {int((t['为正年数'] >= 5).sum())} 种。前 15 和后 5:")
    print(t.head(15).to_string(index=False))
    print(t.tail(5).to_string(index=False))

    print("\n不加任何条件、不限低位、拿 5 天:单看买入时间")
    print(t[(t["低位"] == "不限") & (t["确认"] == "无") & (t["卖点"] == "拿 5 天")].sort_values(["买入日", "买点"]).to_string(index=False))

    ports = []
    for _, row in t.head(5).iterrows():
        d = r[(r["low"] if row["低位"] != "不限" else r["low"].notna()) & (r["day"] == int(row["买入日"].split()[1]))
              & (r["entry"] == row["买点"]) & (r["cond"] == row["确认"]) & (r["exit"] == row["卖点"])]
        ports.append({k: row[k] for k in ("低位", "买入日", "买点", "确认", "卖点")} | portfolio(d, cal))
    print("\n净收益最高的 5 种,放进每只 20%、最多 5 只的账户:")
    print(pd.DataFrame(ports).to_string(index=False))

    (C.ROOT / "docs" / "research" / "round13_two_board_later_entry.json").write_text(json.dumps(
        {"events": int(len(ev)), "path": curve, "combos": t.to_dict("records"), "portfolios": ports},
        ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
