"""第 2 步第十六轮:按第十五轮看到的问题,改进"底部倍量"模式。(只用测算期 2016 至 2022 年)

第十五轮暴露的问题和对应的改法(都是事先想好的,不是看着结果凑的):
  1. 破 5 日线太快,三天就被洗出去       → 止损改用"信号阳线的开盘价"(阳线被吃掉才算走坏),均线放宽并给几天缓冲
  2. 尾盘买最差、突破时买较好            → 只保留突破买入,并且跳空太高的不追
  3. 板块同步放量有用、光头阳线好于涨停  → 作为可选的过滤条件
  4. 另加两个没试过的:市场情绪不在冰点;信号日收盘创 60 日新高(真的突破了平台)

为了不自己骗自己,把测算期再切成两段:
  前段 2016 至 2019  在这里挑组合
  后段 2020 至 2022  只用来验证前段挑出来的组合,不参与挑选
挑选规则事先定死:前段笔数 ≥ 200,按前段每笔净收益从高到低取前 10 名。

另外做一个机器学习排序:用更早年份的事件训练,预测下一年每笔交易的收益,只做预测值最高的两成(逐年滚动,2019 至 2022)。

输出: docs/research/round16_double_volume_tuned.json
用法: python -m research.round16_double_volume_tuned
"""
from __future__ import annotations

import itertools
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from pipeline import config as C
from pipeline.db import connect
from pipeline.sentiment import add_sentiment
from research.round12_two_board_confirm import COST, H, portfolio

# 卖法: (名称, 是否分批止盈, 均线天数或 None, 均线缓冲天数, 是否用放量上影/放量阴, 是否用信号阳线开盘价止损, 固定持有天数或 None)
EXITS = [
    ("A 原版:分批止盈+放量上影/阴+破 5 日线", True, 5, 0, True, False, None),
    ("B 分批止盈+阳线开盘价止损+3 天后破 10 日线", True, 10, 3, False, True, None),
    ("C 阳线开盘价止损+拿满 10 天", False, None, 0, False, True, 10),
    ("D 阳线开盘价止损+3 天后破 10 日线", False, 10, 3, False, True, None),
    ("E 阳线开盘价止损+5 天后破 20 日线", False, 20, 5, False, True, None),
]
MAX_HOLD = 60
SPLIT = 2020  # 买入年份 < SPLIT 是前段


def run_exit(x, i: int, buy: float, stop: float, a: dict, n: int):
    _, scale, ma_n, grace, volsig, use_stop, fixed = x
    ao, ac, ah = a["ao"], a["ac"], a["ah"]
    ma = a[f"ma{ma_n}"] if ma_n else None
    left, got, hit20, hit30, pending = 1.0, 0.0, False, False, False
    last = min(i + (fixed or MAX_HOLD), n - 1)
    for k in range(i + 1, n):
        if scale:
            if not hit20 and ah[k] >= buy * 1.2:
                hit20, got, left = True, got + max(ao[k], buy * 1.2) / 3, left - 1 / 3
            if not hit30 and ah[k] >= buy * 1.3:
                hit30, got, left = True, got + max(ao[k], buy * 1.3) / 3, left - 1 / 3
        bad = k >= last
        if use_stop and ac[k] < stop:
            bad = True
        if ma is not None and k - i > grace and ac[k] < ma[k]:
            bad = True
        if volsig and a["vr"][k] >= 1.5 and (a["yin"][k] or a["shadow"][k] >= 0.03):
            bad = True
        pending = pending or bad
        if pending and not a["down"][k]:
            return k, (got + left * ac[k]) / buy - 1
    return None


def stat(d: pd.DataFrame) -> dict:
    if len(d) == 0:
        return {"笔数": 0, "净收益%": None, "胜率%": None}
    return {"笔数": len(d), "净收益%": round((d["ret"].mean() - COST) * 100, 2), "胜率%": round((d["ret"] > COST).mean() * 100, 1)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_colwidth", 44)
    con = connect()
    con.execute(f"set temp_directory = '{(C.DATA / 'duck_tmp').as_posix()}'; set memory_limit = '1400MB'; set threads = 2")
    market = add_sentiment(con.execute("select * from market order by date").df())
    market["date"] = pd.to_datetime(market["date"])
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
        select date, code, eligible, is_limit_up, streak, close / preclose - 1 as ret1, turnover, amount,
               (high - greatest(open, close)) / preclose as shadow,
               volume / coalesce(hfq_factor, 1) as av, close * coalesce(hfq_factor, 1) as ac
        from bars
    """)
    ev = con.execute(f"""
        with y as (
            select *, lag(av) over w as pv, avg(av) over (partition by code order by date rows between 5 preceding and 1 preceding) as v5,
                   lag(streak) over w as prev_streak, lead(av) over w as nv, lead(date) over w as day2,
                   lag(ac) over w / max(ac) over (partition by code order by date rows between 250 preceding and 1 preceding) as pos250_pre,
                   lag(ac) over w / lag(ac, 61) over w - 1 as ret60_pre,
                   ac / max(ac) over (partition by code order by date rows between 60 preceding and 1 preceding) as vs_high60,
                   lag(ac) over w / lag(ac, 6) over w - 1 as ret5_pre
            from x window w as (partition by code order by date)
        )
        select y.date as day1, y.code, y.is_limit_up as zt, y.ret1, y.av / y.pv as vr_prev, y.av / y.v5 as vr5, y.nv / y.av as v2,
               y.pos250_pre, y.ret60_pre, y.ret5_pre, y.vs_high60, y.turnover, ln(y.amount) as ln_amt, s.sec_vr
        from y asof left join industry_hist i on y.code = i.code and y.date >= i.start_date
        left join sec s on s.date = y.date and s.l1 = substr(i.industry_code, 1, 2)
        where y.eligible and y.date >= date '{C.RESEARCH_START}' and coalesce(y.prev_streak, 0) = 0
          and y.av >= 2 * y.pv and y.av >= 2 * y.v5 and y.pv > 0
          and (y.is_limit_up or (y.ret1 >= 0.05 and y.shadow <= 0.005)) and y.day2 is not null
    """).df()
    ev["day1"] = pd.to_datetime(ev["day1"])
    ev = ev.merge(market[["date", "sentiment"]].rename(columns={"date": "day1"}), on="day1", how="left")
    cal = [d for d in market["date"] if d >= pd.Timestamp(C.RESEARCH_START)]
    print(f"信号日事件 {len(ev)} 次")

    FEATS = ["zt", "ret1", "vr_prev", "vr5", "pos250_pre", "ret60_pre", "ret5_pre", "vs_high60", "turnover", "ln_amt", "sec_vr", "sentiment"]
    codes = sorted(ev["code"].unique())
    ev_by = {c: g for c, g in ev.groupby("code", sort=False)}
    recs = []
    for s in range(0, len(codes), 250):
        bars = con.execute("""
            select date, code, open * coalesce(hfq_factor, 1) as ao, close * coalesce(hfq_factor, 1) as ac,
                   high * coalesce(hfq_factor, 1) as ah, volume / coalesce(hfq_factor, 1) as av,
                   (high - greatest(open, close)) / preclose as shadow, close < open and close < preclose as yin,
                   open_at_limit, is_limit_down
            from bars where code in (select unnest(?)) order by code, date
        """, [codes[s:s + 250]]).df()
        for c, g in bars.groupby("code", sort=False):
            acs, av = pd.Series(g["ac"].to_numpy()), pd.Series(g["av"].to_numpy())
            a = {"ao": g["ao"].to_numpy(), "ac": acs.to_numpy(), "ah": g["ah"].to_numpy(),
                 "ma5": acs.rolling(5).mean().to_numpy(), "ma10": acs.rolling(10).mean().to_numpy(), "ma20": acs.rolling(20).mean().to_numpy(),
                 "vr": (av / av.rolling(5).mean().shift(1)).fillna(0).to_numpy(),
                 "shadow": g["shadow"].to_numpy(), "yin": g["yin"].to_numpy(), "down": g["is_limit_down"].to_numpy()}
            dates = g["date"].to_numpy().astype("datetime64[D]")
            ol = g["open_at_limit"].to_numpy()
            n = len(dates)
            for e in ev_by[c].itertuples():
                i1 = int(np.searchsorted(dates, np.datetime64(e.day1, "D")))
                stop = a["ao"][i1]
                entries = []
                if i1 + 1 < n and not ol[i1 + 1] and a["ah"][i1 + 1] > a["ah"][i1]:
                    entries.append(("第 2 天突破", i1 + 1, a["ah"][i1]))
                if e.v2 >= 0.9 and i1 + 2 < n and not ol[i1 + 2] and a["ah"][i1 + 2] > a["ah"][i1 + 1]:
                    entries.append(("第 3 天突破", i1 + 2, a["ah"][i1 + 1]))
                for name, it, trig in entries:
                    buy = max(a["ao"][it], trig)
                    for x in EXITS:
                        out = run_exit(x, it, buy, stop, a, n)
                        if out is None or dates[out[0]] >= H:
                            continue
                        recs.append((e.Index, name, x[0], pd.Timestamp(dates[it]), pd.Timestamp(dates[out[0]]), out[1], out[0] - it,
                                     buy / trig - 1))
        del bars
    con.close()
    r = pd.DataFrame(recs, columns=["ev", "entry", "exit", "buy_date", "sell_date", "ret", "days", "gap"]).join(ev, on="ev")
    r["year"] = r["buy_date"].dt.year
    r["early"] = r["year"] < SPLIT

    # ---------- 一、先看只换卖法的效果(不加任何过滤) ----------
    base = []
    for (en, xn), d in r.groupby(["entry", "exit"]):
        base.append({"买入": en, "卖出": xn, **stat(d), "平均持有天数": round(d["days"].mean(), 1),
                     "前段净收益%": stat(d[d["early"]])["净收益%"], "后段净收益%": stat(d[~d["early"]])["净收益%"]})
    base = pd.DataFrame(base)
    print("\n一、不加过滤,只换卖法:")
    print(base.to_string(index=False))

    # ---------- 二、过滤条件的网格:前段挑,后段验 ----------
    F = {
        "光头阳线": ~r["zt"], "板块同步放量": r["sec_vr"] >= 1.3, "60 日涨幅≤10%": r["ret60_pre"] <= 0.10,
        "情绪不在冰点": r["sentiment"] >= C.SENTIMENT_COLD_BELOW, "收盘创 60 日新高": r["vs_high60"] >= 1.0, "跳空不超过 3%": r["gap"] <= 0.03,
    }
    names = list(F)
    grid = []
    for (en, xn), idx in r.groupby(["entry", "exit"]).groups.items():
        sub_idx = pd.Series(True, index=idx)
        for on in itertools.product([False, True], repeat=len(names)):
            m = sub_idx.copy()
            for nm, o in zip(names, on):
                if o:
                    m &= F[nm].loc[idx]
            d = r.loc[m.index[m]]
            e, l = d[d["early"]], d[~d["early"]]
            if len(e) < 200:
                continue
            se, sl = stat(e), stat(l)
            grid.append({"买入": en, "卖出": xn, "过滤": "、".join(nm for nm, o in zip(names, on) if o) or "无",
                         "前段笔数": se["笔数"], "前段净收益%": se["净收益%"], "前段胜率%": se["胜率%"],
                         "后段笔数": sl["笔数"], "后段净收益%": sl["净收益%"], "后段胜率%": sl["胜率%"],
                         **{str(y): round((v - COST) * 100, 1) for y, v in d.groupby("year")["ret"].mean().items()}})
    g = pd.DataFrame(grid).sort_values("前段净收益%", ascending=False)
    pos_e = g[g["前段净收益%"] > 0]
    print(f"\n二、共 {len(g)} 种组合(前段笔数 ≥ 200)。前段为正 {len(pos_e)} 种;其中后段也为正 {int((pos_e['后段净收益%'] > 0).sum())} 种;"
          f"后段为正的总数 {int((g['后段净收益%'] > 0).sum())} 种。")
    print(f"前段和后段净收益的相关系数:{g['前段净收益%'].corr(g['后段净收益%']):.2f}")
    top = g.head(10)
    print("按前段挑出的前 10 名,以及它们在后段的表现:")
    print(top.to_string(index=False))

    # 每个过滤条件单独的贡献:开和关时,所有组合的平均净收益(前段、后段分开)
    contrib = []
    for nm in names:
        on = g["过滤"].str.contains(nm, regex=False)
        contrib.append({"过滤条件": nm, "前段:加上后平均变化": round(g[on]["前段净收益%"].mean() - g[~on]["前段净收益%"].mean(), 2),
                        "后段:加上后平均变化": round(g[on]["后段净收益%"].mean() - g[~on]["后段净收益%"].mean(), 2)})
    print("\n每个过滤条件的平均贡献(百分点):")
    print(pd.DataFrame(contrib).to_string(index=False))

    # 前 5 名放进账户,整段和后段分别看
    ports = []
    for _, row in top.head(5).iterrows():
        m = (r["entry"] == row["买入"]) & (r["exit"] == row["卖出"])
        for nm in names:
            if nm in row["过滤"]:
                m &= F[nm]
        p_all = portfolio(r[m], cal)
        p_late = portfolio(r[m & ~r["early"]], [d for d in cal if d.year >= SPLIT])
        ports.append({"买入": row["买入"], "卖出": row["卖出"], "过滤": row["过滤"], "7 年累计%": p_all["累计%"], "最大回撤%": p_all["最大回撤%"],
                      "成交笔数": p_all["成交笔数"], "后段累计%": p_late["累计%"], "后段最大回撤%": p_late["最大回撤%"],
                      **{k: v for k, v in p_all.items() if k.isdigit()}})
    print("\n前 5 名放进每只 20%、最多 5 只的账户:")
    print(pd.DataFrame(ports).to_string(index=False))

    # ---------- 三、机器学习排序(逐年滚动) ----------
    ml_rows = []
    for en, xn in (("第 2 天突破", EXITS[1][0]), ("第 2 天突破", EXITS[3][0])):
        d = r[(r["entry"] == en) & (r["exit"] == xn)].copy()
        X = d[FEATS + ["gap"]].astype(float)
        parts = []
        for y in (2019, 2020, 2021, 2022):
            tr = (d["sell_date"] < pd.Timestamp(f"{y}-01-01")).to_numpy()  # 训练样本必须在这一年之前就已经卖出
            te = (d["year"] == y).to_numpy()
            mdl = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=200,
                                                l2_regularization=1.0, random_state=0)
            mdl.fit(X[tr], d["ret"].clip(-0.2, 0.4)[tr])
            t = d[te].copy()
            t["pred"] = mdl.predict(X[te])
            t["top"] = t["pred"] >= t["pred"].quantile(0.8)  # 注:分位数用了当年全年的预测值,实盘要改用上一年的门槛
            parts.append(t)
        t = pd.concat(parts)
        row = {"买入": en, "卖出": xn, "全部:笔数": len(t), "全部:净收益%": stat(t)["净收益%"],
               "前两成:笔数": int(t["top"].sum()), "前两成:净收益%": stat(t[t["top"]])["净收益%"], "前两成:胜率%": stat(t[t["top"]])["胜率%"],
               "排序相关(IC)": round(t["pred"].corr(t["ret"], method="spearman"), 3)}
        for y, dd in t[t["top"]].groupby("year"):
            row[str(y)] = round((dd["ret"].mean() - COST) * 100, 1)
        row["账户累计%(2019-2022)"] = portfolio(t[t["top"]], [c for c in cal if c.year >= 2019])["累计%"]
        ml_rows.append(row)
    print("\n三、机器学习排序,只做预测值最高的两成(2019 至 2022,逐年滚动):")
    print(pd.DataFrame(ml_rows).to_string(index=False))

    (C.ROOT / "docs" / "research" / "round16_double_volume_tuned.json").write_text(json.dumps(
        {"events": int(len(ev)), "exit_only": base.to_dict("records"), "grid_size": int(len(g)),
         "grid_early_positive": int(len(pos_e)), "grid_early_and_late_positive": int((pos_e["后段净收益%"] > 0).sum()),
         "grid_late_positive": int((g["后段净收益%"] > 0).sum()), "early_late_corr": round(float(g["前段净收益%"].corr(g["后段净收益%"])), 3),
         "top10_by_early": top.to_dict("records"), "filter_contrib": contrib, "portfolios": ports, "ml": ml_rows},
        ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
