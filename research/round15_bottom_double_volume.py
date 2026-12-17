"""第 2 步第十五轮:底部倍量,次日量能持平或更高,放量突破时买,分批止盈、放量阴或破 5 日线清仓。(只用测算期 2016 至 2022 年)

这一轮的模式不是打板,是一个量价形态。事先定好的定义(不看结果再改):

第 1 天(信号日)
  倍量    成交量 ≥ 前一天的 2 倍,并且 ≥ 前 5 天平均量的 2 倍(成交量按复权因子折算,除权日不会被误判)
  形态    涨停 / 光头阳线(涨 5% 以上、上影线不超过前收盘的 0.5%、当天没涨停)
  启动    前一天没有涨停(这是第一根)
  低位    L1 前一天股价比一年内最高点低 30% 以上 / L2 此前 60 日涨幅 ≤ 10% / L0 不限
第 2 天
  量能    成交量 ≥ 第 1 天的 0.9 倍(基本持平或更高)
板块
  同步放量  第 1 天所在申万一级行业的成交额 ≥ 它前 5 天平均的 1.3 倍 / 不限
买入(日线近似,分时的"放量突破横盘价"看不到)
  第 2 天突破  只用第 1 天的条件;第 2 天价格越过第 1 天最高价时买,成交价 = max(开盘价, 第 1 天最高价)
  第 2 天尾盘  第 1、2 天条件都满足,第 2 天收盘价买(收盘封涨停买不到)
  第 3 天突破  第 1、2 天条件都满足;第 3 天价格越过第 2 天最高价时买,成交价 = max(开盘价, 第 2 天最高价)
  开盘就在涨停价的买不到。
卖出(买入当天不能卖;收盘封死跌停顺延;最多拿 60 个交易日)
  X1 全套    涨到 +20% 卖三分之一,+30% 再卖三分之一;出现放量上影、放量阴线或收盘跌破 5 日线,当天尾盘全部卖掉
  X2 不止盈  只按放量阴线、跌破 5 日线清仓
  X3 放宽    和 X1 一样,但均线换成 10 日线
  放量 = 成交量 ≥ 前 5 天平均的 1.5 倍;上影 = 上影线 ≥ 前收盘的 3%;阴线 = 收盘低于开盘且当天下跌
成本 0.55%(一买一卖)。

输出: docs/research/round15_bottom_double_volume.json
用法: python -m research.round15_bottom_double_volume
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from pipeline import config as C
from pipeline.db import connect
from research.round12_two_board_confirm import COST, H, portfolio

EXITS = ["X1 全套", "X2 不止盈", "X3 放宽到 10 日线"]
MAX_HOLD = 60


def run_exit(kind: int, i: int, buy: float, a: dict, n: int):
    """返回 (卖完那一行, 收益, 是否到过 +20%, 是否到过 +30%)。i 是买入那一行。"""
    ao, ac, ah = a["ao"], a["ac"], a["ah"]
    ma = a["ma10"] if kind == 2 else a["ma5"]
    left, got, hit20, hit30, pending = 1.0, 0.0, False, False, False
    last = min(i + MAX_HOLD, n - 1)
    for k in range(i + 1, n):
        if kind != 1:
            if not hit20 and ah[k] >= buy * 1.2:
                hit20 = True
                got += max(ao[k], buy * 1.2) / 3
                left -= 1 / 3
            if not hit30 and ah[k] >= buy * 1.3:
                hit30 = True
                got += max(ao[k], buy * 1.3) / 3
                left -= 1 / 3
        big = a["vr"][k] >= 1.5
        bad = ac[k] < ma[k] or (big and a["yin"][k]) or (kind != 1 and big and a["shadow"][k] >= 0.03)
        if bad or k >= last:
            pending = True
        if pending and not a["down"][k]:
            return k, (got + left * ac[k]) / buy - 1, hit20, hit30
    return None


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_colwidth", 30)
    con = connect()
    con.execute(f"set temp_directory = '{(C.DATA / 'duck_tmp').as_posix()}'; set memory_limit = '1400MB'; set threads = 2")
    con.execute("""
        create temp table sec as
        with s as (
            select x.date, substr(i.industry_code, 1, 2) as l1, sum(x.amount) as amt
            from bars x asof left join industry_hist i on x.code = i.code and x.date >= i.start_date
            group by 1, 2
        )
        select date, l1, amt / avg(amt) over (partition by l1 order by date rows between 5 preceding and 1 preceding) as sec_vr
        from s where l1 is not null
    """)
    con.execute("""
        create temp table x as
        select date, code, eligible, is_limit_up, streak, close / preclose - 1 as ret1,
               (high - greatest(open, close)) / preclose as shadow,
               volume / coalesce(hfq_factor, 1) as av, close * coalesce(hfq_factor, 1) as ac
        from bars
    """)
    ev = con.execute(f"""
        with y as (
            select *, lag(av) over w as pv, avg(av) over (partition by code order by date rows between 5 preceding and 1 preceding) as v5,
                   lag(streak) over w as prev_streak, lead(av) over w as nv, lead(date) over w as day2,
                   lag(ac) over w / max(ac) over (partition by code order by date rows between 250 preceding and 1 preceding) as pos250_pre,
                   lag(ac) over w / lag(ac, 61) over w - 1 as ret60_pre
            from x window w as (partition by code order by date)
        )
        select y.date as day1, y.code, y.is_limit_up as zt, y.nv / y.av as v2, y.pos250_pre, y.ret60_pre, s.sec_vr
        from y asof left join industry_hist i on y.code = i.code and y.date >= i.start_date
        left join sec s on s.date = y.date and s.l1 = substr(i.industry_code, 1, 2)
        where y.eligible and y.date >= date '{C.RESEARCH_START}' and coalesce(y.prev_streak, 0) = 0
          and y.av >= 2 * y.pv and y.av >= 2 * y.v5 and y.pv > 0
          and (y.is_limit_up or (y.ret1 >= 0.05 and y.shadow <= 0.005)) and y.day2 is not null
    """).df()
    cal = [pd.Timestamp(d) for (d,) in con.execute(f"select date from market where date >= date '{C.RESEARCH_START}' order by date").fetchall()]
    print(f"第 1 天符合(倍量 + 涨停或光头阳线 + 前一天没涨停)的事件:{len(ev)} 次,其中涨停 {int(ev['zt'].sum())} 次;"
          f"第 2 天量能跟上的 {int((ev['v2'] >= 0.9).sum())} 次({(ev['v2'] >= 0.9).mean() * 100:.0f}%)")

    codes = sorted(ev["code"].unique())
    ev_by = {c: g for c, g in ev.groupby("code", sort=False)}
    recs, reach = [], []
    for s in range(0, len(codes), 250):
        bars = con.execute("""
            select date, code, open * coalesce(hfq_factor, 1) as ao, close * coalesce(hfq_factor, 1) as ac,
                   high * coalesce(hfq_factor, 1) as ah, volume / coalesce(hfq_factor, 1) as av,
                   (high - greatest(open, close)) / preclose as shadow, close < open and close < preclose as yin,
                   open_at_limit, is_limit_up, is_limit_down
            from bars where code in (select unnest(?)) order by code, date
        """, [codes[s:s + 250]]).df()
        for c, g in bars.groupby("code", sort=False):
            ac, av = g["ac"].to_numpy(), pd.Series(g["av"].to_numpy())
            a = {"ao": g["ao"].to_numpy(), "ac": ac, "ah": g["ah"].to_numpy(), "ma5": pd.Series(ac).rolling(5).mean().to_numpy(),
                 "ma10": pd.Series(ac).rolling(10).mean().to_numpy(), "vr": (av / av.rolling(5).mean().shift(1)).fillna(0).to_numpy(),
                 "shadow": g["shadow"].to_numpy(), "yin": g["yin"].to_numpy(), "down": g["is_limit_down"].to_numpy()}
            dates = g["date"].to_numpy().astype("datetime64[D]")
            ol, up = g["open_at_limit"].to_numpy(), g["is_limit_up"].to_numpy()
            n = len(dates)
            for e in ev_by[c].itertuples():
                i1 = int(np.searchsorted(dates, np.datetime64(e.day1, "D")))
                d2ok = e.v2 >= 0.9
                entries = []
                if i1 + 1 < n and not ol[i1 + 1] and a["ah"][i1 + 1] > a["ah"][i1]:
                    entries.append(("第 2 天突破(只看第 1 天)", i1 + 1, max(a["ao"][i1 + 1], a["ah"][i1])))
                if d2ok and i1 + 1 < n and not up[i1 + 1]:
                    entries.append(("第 2 天尾盘", i1 + 1, ac[i1 + 1]))
                if d2ok and i1 + 2 < n and not ol[i1 + 2] and a["ah"][i1 + 2] > a["ah"][i1 + 1]:
                    entries.append(("第 3 天突破", i1 + 2, max(a["ao"][i1 + 2], a["ah"][i1 + 1])))
                if d2ok and i1 + 21 < n and dates[i1 + 21] < H:  # 第 2 天收盘之后 20 天内最高到过哪里
                    reach.append(a["ah"][i1 + 2:i1 + 22].max() / ac[i1 + 1] - 1)
                for name, it, buy in entries:
                    for xk, xn in enumerate(EXITS):
                        out = run_exit(xk, it, buy, a, n)
                        if out is None or dates[out[0]] >= H:
                            continue
                        j, ret, h20, h30 = out
                        recs.append((c, e.zt, e.pos250_pre, e.ret60_pre, e.sec_vr, name, xn, pd.Timestamp(dates[it]), pd.Timestamp(dates[j]),
                                     ret, j - it, h20, h30))
        del bars
    con.close()
    r = pd.DataFrame(recs, columns=["code", "zt", "pos250_pre", "ret60_pre", "sec_vr", "entry", "exit", "buy_date", "sell_date", "ret", "days",
                                    "hit20", "hit30"])
    r["year"] = r["buy_date"].dt.year
    reach = np.array(reach)
    reach_stat = {f"≥{int(x * 100)}%": round(float((reach >= x).mean()) * 100, 1) for x in (0.1, 0.2, 0.3, 0.5)}
    print("第 1、2 天都符合的,从第 2 天收盘算起 20 个交易日内最高涨到过多少(占比%):", reach_stat)

    lows = {"L1 比一年高点低 30%": r["pos250_pre"] <= 0.70, "L2 60 日涨幅 ≤ 10%": r["ret60_pre"] <= 0.10, "L0 不限": r["ret"].notna()}
    shapes = {"涨停": r["zt"], "光头阳线": ~r["zt"], "两种都算": r["ret"].notna()}
    secs = {"板块同步放量": r["sec_vr"] >= 1.3, "不限": r["ret"].notna()}
    rows, masks = [], {}
    for ln, lm in lows.items():
        for sn, sm in shapes.items():
            for cn, cm in secs.items():
                for (en, xn), d in r[lm & sm & cm].groupby(["entry", "exit"]):
                    if len(d) < 30:
                        continue
                    ym = d.groupby("year")["ret"].mean() - COST
                    key = (ln, sn, cn, en, xn)
                    masks[key] = d
                    rows.append({"低位": ln, "形态": sn, "板块": cn, "买入": en, "卖出": xn, "笔数": len(d),
                                 "净收益%": round((d["ret"].mean() - COST) * 100, 2), "中位数%": round((d["ret"].median() - COST) * 100, 2),
                                 "胜率%": round((d["ret"] > COST).mean() * 100, 1), "到过+20%的占比%": round(d["hit20"].mean() * 100, 1),
                                 "平均持有天数": round(d["days"].mean(), 1), "为正年数": int((ym > 0).sum()),
                                 **{str(y): round(v * 100, 1) for y, v in ym.items()}})
    t = pd.DataFrame(rows).sort_values("净收益%", ascending=False)
    print(f"\n共 {len(t)} 种组合。净收益为正 {int((t['净收益%'] > 0).sum())} 种;7 年里 ≥5 年为正 {int((t['为正年数'] >= 5).sum())} 种。前 15 和后 5:")
    print(t.head(15).to_string(index=False))
    print(t.tail(5).to_string(index=False))

    print("\n照原话的那一组(L2 低位、两种形态都算、X1 全套卖法):")
    print(t[(t["低位"].str.startswith("L2")) & (t["形态"] == "两种都算") & (t["卖出"] == EXITS[0])].sort_values(["板块", "买入"]).to_string(index=False))
    print("\n同上,换三种卖法(板块不限、第 3 天突破):")
    print(t[(t["低位"].str.startswith("L2")) & (t["形态"] == "两种都算") & (t["板块"] == "不限") & (t["买入"] == "第 3 天突破")].to_string(index=False))

    ports = []
    pick = pd.concat([t.head(5), t[(t["低位"].str.startswith("L2")) & (t["形态"] == "两种都算") & (t["卖出"] == EXITS[0])]]).drop_duplicates(
        ["低位", "形态", "板块", "买入", "卖出"])
    for _, row in pick.iterrows():
        key = tuple(row[k] for k in ("低位", "形态", "板块", "买入", "卖出"))
        ports.append(dict(zip(("低位", "形态", "板块", "买入", "卖出"), key)) | portfolio(masks[key], cal))
    print("\n放进每只 20%、最多 5 只的账户(净收益最高的 5 种 + 照原话的那一组):")
    print(pd.DataFrame(ports).to_string(index=False))

    (C.ROOT / "docs" / "research" / "round15_bottom_double_volume.json").write_text(json.dumps(
        {"events_day1": int(len(ev)), "events_day2_ok": int((ev["v2"] >= 0.9).sum()), "reach_within_20d": reach_stat,
         "combos": t.to_dict("records"), "portfolios": ports}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
