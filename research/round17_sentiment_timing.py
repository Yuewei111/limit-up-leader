"""第 2 步第十七轮:用市场情绪决定什么时候买、什么时候卖。(只用测算期 2016 至 2022 年)

前面十六轮都在挑"买哪只"。这一轮换个问题:不挑股票,挑日子。
把每天"当天所有买得到的涨停股,次日开盘买、断板当天尾盘卖"的平均净收益,当作那一天的"打板收益"。
然后看:收盘后已知的市场情绪指标,能不能分辨出哪些日子的打板收益高。

防止自己骗自己的办法和第十六轮一样:前段 2016 至 2019 看规律,后段 2020 至 2022 验证。

一、逐个指标:每个情绪指标和"当天打板收益"的排序相关,前段、后段分开算。两段方向一致才算数。
二、事先写好的十种"情绪状态"(都是短线常说的说法),看每种状态下的打板收益。
三、机器学习择时:用更早年份训练,预测当天的打板收益,预测为正才买(2019 至 2022 逐年滚动)。
    再把它套到每日名单(机器学习版评分前 5)的模拟账户上,和不择时的对比。
四、卖出:持有期间,如果某天收盘后的情绪状态变差,当天尾盘就卖,不等断板。和原来的卖法对比。

输出: docs/research/round17_sentiment_timing.json
用法: python -m research.round17_sentiment_timing
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from pipeline import config as C
from pipeline import sim
from pipeline.db import connect
from pipeline.sentiment import add_sentiment
from research.round12_two_board_confirm import COST

SPLIT = 2020
TEST_YEARS = (2019, 2020, 2021, 2022)


def day_features(market: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    m = add_sentiment(market)
    m["date"] = pd.to_datetime(m["date"])
    for c in ("top_prev_cont", "prev_up_cont", "top_prev_ret"):
        m[c] = m[c].astype(float)
    m["sent_chg1"] = m["sentiment"].diff()
    m["sent_chg3"] = m["sentiment"].diff(3)
    m["sent_vs_ma5"] = m["sentiment"] - m["sentiment"].rolling(5).mean()
    m["sent_min3_prev"] = m["sentiment"].shift(1).rolling(3).min()
    m["mkt_ret5"] = m["mkt_ret"].rolling(5).sum()
    m["mkt_ret20"] = m["mkt_ret"].rolling(20).sum()
    m["down_share"] = m["n_down"] / m["n_stocks"]
    m["up_share"] = m["n_up"] / m["n_stocks"]
    m["one_word_share"] = m["n_one_word"] / m["n_up"].clip(lower=1)
    m["streak2_share"] = m["n_streak2"] / m["n_up"].clip(lower=1)
    feats = ["sentiment", "sent_chg1", "sent_chg3", "sent_vs_ma5", "up_share", "down_share", "broken_ratio", "max_streak", "max_streak_chg",
             "prev_up_ret", "prev_up_ret_ma3", "prev_up_cont", "top_prev_ret", "top_prev_cont", "mkt_ret", "mkt_ret5", "mkt_ret20",
             "adv_ratio", "n_up_ratio5", "one_word_share", "streak2_share"]
    return m, feats


NAMES = {"sentiment": "情绪分", "sent_chg1": "情绪分比昨天的变化", "sent_chg3": "情绪分比 3 天前的变化", "sent_vs_ma5": "情绪分减去 5 日均值",
         "up_share": "涨停家数占比", "down_share": "跌停家数占比", "broken_ratio": "炸板比例", "max_streak": "最高连板数",
         "max_streak_chg": "最高连板数的变化", "prev_up_ret": "昨日涨停股今日平均收益", "prev_up_ret_ma3": "同上,3 日平均",
         "prev_up_cont": "昨日涨停股今日连板率", "top_prev_ret": "昨日最高板今日收益", "top_prev_cont": "昨日最高板今日是否晋级",
         "mkt_ret": "当天全市场平均涨跌", "mkt_ret5": "近 5 日全市场涨跌", "mkt_ret20": "近 20 日全市场涨跌", "adv_ratio": "上涨家数占比",
         "n_up_ratio5": "涨停家数相对 5 日均值", "one_word_share": "一字板占涨停的比例", "streak2_share": "连板股占涨停的比例"}


def states(m: pd.DataFrame) -> dict[str, pd.Series]:
    s = m["sentiment"]
    return {
        "冰点(情绪分 < 35)": s < C.SENTIMENT_COLD_BELOW,
        "冰点回暖(前 3 天到过冰点,今天比昨天升 10 分以上)": (m["sent_min3_prev"] < C.SENTIMENT_COLD_BELOW) & (m["sent_chg1"] >= 10),
        "升温中(高于 5 日均值且比昨天高)": (m["sent_vs_ma5"] > 0) & (m["sent_chg1"] > 0),
        "降温中(低于 5 日均值且比昨天低)": (m["sent_vs_ma5"] < 0) & (m["sent_chg1"] < 0),
        "高潮(情绪分 ≥ 65)": s >= C.SENTIMENT_HOT_FROM,
        "高潮退潮(昨天 ≥ 65,今天降 10 分以上)": (s.shift(1) >= C.SENTIMENT_HOT_FROM) & (m["sent_chg1"] <= -10),
        "赚钱效应好(昨日涨停股今天平均赚,3 日平均也赚)": (m["prev_up_ret"] > 0) & (m["prev_up_ret_ma3"] > 0),
        "亏钱效应(昨日涨停股今天平均亏 2% 以上)": m["prev_up_ret"] < -0.02,
        "龙头被杀(昨日最高板今天跌 5% 以上)": m["top_prev_ret"] < -0.05,
        "大盘向上(近 20 日全市场平均上涨)": m["mkt_ret20"] > 0,
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_colwidth", 60)
    con = connect()
    con.execute(f"set temp_directory = '{(C.DATA / 'duck_tmp').as_posix()}'; set memory_limit = '1400MB'; set threads = 2")
    m, FEATS = day_features(con.execute("select * from market order by date").df())
    f = con.execute(f"""
        select date, code, next_date, ret_hold_close, hold_close_date from features
        where date >= date '{C.RESEARCH_START}' and n1_traded and not n1_open_at_limit and ret_hold_close is not null
    """).df()
    for c in ("date", "next_date", "hold_close_date"):
        f[c] = pd.to_datetime(f[c])
    f["net"] = f["ret_hold_close"] - COST
    f["year"] = f["date"].dt.year
    print(f"买得到的涨停股样本 {len(f)} 个,每笔平均净收益 {f['net'].mean() * 100:.2f}%")

    day = f.groupby("date").agg(y=("net", "mean"), n=("net", "size")).reset_index().merge(m, on="date", how="left")
    day = day.dropna(subset=["sentiment"]).reset_index(drop=True)
    day["year"] = day["date"].dt.year
    early, late = day[day["year"] < SPLIT], day[day["year"] >= SPLIT]
    print(f"有样本的交易日 {len(day)} 天(前段 {len(early)},后段 {len(late)})。当天打板收益的日平均:前段 {early['y'].mean() * 100:.2f}%,后段 {late['y'].mean() * 100:.2f}%")

    # ---------- 一、逐个指标 ----------
    uni = []
    for c in FEATS:
        ie, il = early[c].corr(early["y"], method="spearman"), late[c].corr(late["y"], method="spearman")
        q = pd.qcut(day[c].rank(method="first"), 5, labels=False)
        uni.append({"指标": NAMES[c], "前段相关": round(ie, 3), "后段相关": round(il, 3), "方向一致": "是" if ie * il > 0 else "否",
                    "最低两成的日子%": round(day[q == 0]["y"].mean() * 100, 2), "最高两成的日子%": round(day[q == 4]["y"].mean() * 100, 2)})
    uni = pd.DataFrame(uni).sort_values("前段相关", key=abs, ascending=False)
    print("\n一、每个情绪指标和当天打板收益的排序相关:")
    print(uni.to_string(index=False))

    # ---------- 二、十种情绪状态 ----------
    st = states(m.set_index("date").reindex(day["date"]).reset_index())
    rows = []
    for name, mask in st.items():
        mask = mask.fillna(False).to_numpy()
        r = {"状态": name, "天数占比%": round(mask.mean() * 100, 1)}
        for seg, sel in (("前段", (day["year"] < SPLIT).to_numpy()), ("后段", (day["year"] >= SPLIT).to_numpy())):
            on, off = day[mask & sel], day[~mask & sel]
            r[f"{seg}:在状态内%"] = round(on["y"].mean() * 100, 2) if len(on) else None
            r[f"{seg}:不在状态内%"] = round(off["y"].mean() * 100, 2)
            r[f"{seg}天数"] = len(on)
        rows.append(r)
    st_tab = pd.DataFrame(rows)
    print("\n二、十种情绪状态下的当天打板收益(日平均):")
    print(st_tab.to_string(index=False))

    # ---------- 三、机器学习择时 ----------
    parts = []
    for y in TEST_YEARS:
        cut = pd.Timestamp(f"{y}-01-01")
        tr = day[day["date"] < cut - pd.Timedelta(days=30)]  # 留出一个月,保证训练样本的交易都已经卖出
        te = day[day["year"] == y].copy()
        mdl = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=40, l2_regularization=1.0,
                                            random_state=0)
        mdl.fit(tr[FEATS], tr["y"].clip(-0.08, 0.08))
        te["pred"] = mdl.predict(te[FEATS])
        te["thr"] = np.quantile(mdl.predict(tr[FEATS]), 0.7)  # 门槛:训练期预测值的前三成
        parts.append(te)
    p = pd.concat(parts)
    p["on_pos"] = p["pred"] > 0
    p["on_top"] = p["pred"] >= p["thr"]
    ml = []
    for name, col in (("预测为正才买", "on_pos"), ("预测值排在历史前三成才买", "on_top")):
        row = {"规则": name, "买入天数占比%": round(p[col].mean() * 100, 1), "买的日子%": round(p[p[col]]["y"].mean() * 100, 2) if p[col].any() else None,
               "不买的日子%": round(p[~p[col]]["y"].mean() * 100, 2), "排序相关": round(p["pred"].corr(p["y"], method="spearman"), 3)}
        for y, d in p.groupby("year"):
            row[f"{y} 买"] = round(d[d[col]]["y"].mean() * 100, 2) if d[col].any() else None
            row[f"{y} 不买"] = round(d[~d[col]]["y"].mean() * 100, 2) if (~d[col]).any() else None
        ml.append(row)
    print("\n三、机器学习择时(2019 至 2022,逐年滚动)。数字是当天打板收益的日平均:")
    print(pd.DataFrame(ml).to_string(index=False))

    # 套到每日名单的模拟账户上
    preds = pd.read_parquet(C.DATA / "research_preds.parquet")
    preds["date"] = pd.to_datetime(preds["date"])
    picks = preds[preds["s_ml"] >= C.MIN_SCORE].sort_values(["date", "s_ml"], ascending=[True, False]).groupby("date").head(C.MAX_PICKS).copy()
    picks["rank"] = picks.groupby("date").cumcount() + 1
    bars = con.execute(f"""
        select date, code, open, close, hfq_factor, limit_c, is_limit_up, open_at_limit, open_at_down, is_limit_down
        from bars where date >= date '2018-12-01' and code in (select unnest(?))
    """, [sorted(picks["code"].unique())]).df()
    bars["date"] = pd.to_datetime(bars["date"])
    cal = [d for d in m["date"] if d >= pd.Timestamp("2019-01-01")]
    tiers = dict(zip(m["date"], m["tier"]))
    on_days = {k: set(p[p[c]]["date"]) for k, c in (("预测为正才买", "on_pos"), ("预测值排在历史前三成才买", "on_top"))}
    st_m = states(m)
    on_days["赚钱效应好才买"] = set(m["date"][st_m["赚钱效应好(昨日涨停股今天平均赚,3 日平均也赚)"].fillna(False)])
    on_days["不在降温中才买"] = set(m["date"][~st_m["降温中(低于 5 日均值且比昨天低)"].fillna(False)])
    acct = []
    for name, days in [("不择时", None)] + list(on_days.items()):
        pk = picks if days is None else picks[picks["date"].isin(days)]
        daily, trades = sim.run(pk[["date", "code", "rank"]], bars, cal, tiers, use_gate=False, sell_rule="break_close")
        s = sim.summarize(daily, trades)
        yr = daily.assign(y=daily["date"].dt.year).groupby("y")["equity"].last()
        prev = [C.INITIAL_CASH] + yr.tolist()[:-1]
        acct.append({"择时": name, "累计%": s["累计收益%"], "最大回撤%": s["最大回撤%"], "交易笔数": s["交易笔数"], "胜率%": s["胜率%"],
                     "每笔平均%": s["平均每笔收益%"], **{str(int(y)): round((v / p0 - 1) * 100, 1) for (y, v), p0 in zip(yr.items(), prev)}})
    print("\n每日名单(机器学习版评分前 5)的模拟账户,2019 至 2022,加上不同的择时:")
    print(pd.DataFrame(acct).to_string(index=False))

    # ---------- 四、情绪变差就卖 ----------
    sell_flags = {
        "亏钱效应那天尾盘就卖": set(m["date"][st_m["亏钱效应(昨日涨停股今天平均亏 2% 以上)"].fillna(False)]),
        "龙头被杀那天尾盘就卖": set(m["date"][st_m["龙头被杀(昨日最高板今天跌 5% 以上)"].fillna(False)]),
        "降温中那天尾盘就卖": set(m["date"][st_m["降温中(低于 5 日均值且比昨天低)"].fillna(False)]),
    }
    flag_arr = {k: {np.datetime64(d, "D") for d in v} for k, v in sell_flags.items()}
    codes = sorted(f["code"].unique())
    f_by = {c: g for c, g in f.groupby("code", sort=False)}
    out = []
    for s0 in range(0, len(codes), 300):
        b = con.execute("""
            select date, code, open * coalesce(hfq_factor, 1) as ao, close * coalesce(hfq_factor, 1) as ac, is_limit_down
            from bars where code in (select unnest(?)) order by code, date
        """, [codes[s0:s0 + 300]]).df()
        for c, g in b.groupby("code", sort=False):
            dates = g["date"].to_numpy().astype("datetime64[D]")
            ao, ac, down = g["ao"].to_numpy(), g["ac"].to_numpy(), g["is_limit_down"].to_numpy()
            for e in f_by[c].itertuples():
                ib = int(np.searchsorted(dates, np.datetime64(e.next_date, "D")))
                ie = int(np.searchsorted(dates, np.datetime64(e.hold_close_date, "D")))
                base = ac[ie] / ao[ib] - 1
                rec = [e.Index, base]
                for k, days in flag_arr.items():
                    j = next((t for t in range(ib + 1, ie) if dates[t] in days and not down[t]), ie)  # 买入当天不能卖
                    rec.append(ac[j] / ao[ib] - 1)
                out.append(rec)
        del b
    con.close()
    o = pd.DataFrame(out, columns=["idx", "原卖法"] + list(sell_flags)).set_index("idx").join(f[["year", "ret_hold_close"]])
    print(f"\n自己算的原卖法收益和指标表里的相差(应接近 0):{(o['原卖法'] - o['ret_hold_close']).abs().mean():.5f}")
    sell = []
    for k in ["原卖法"] + list(sell_flags):
        sell.append({"卖法": k, "每笔净收益%": round((o[k].mean() - COST) * 100, 2), "胜率%": round((o[k] > COST).mean() * 100, 1),
                     "提前卖出的占比%": round((o[k] != o["原卖法"]).mean() * 100, 1),
                     "前段%": round((o[o["year"] < SPLIT][k].mean() - COST) * 100, 2), "后段%": round((o[o["year"] >= SPLIT][k].mean() - COST) * 100, 2)})
    print("四、持有期间情绪变差就提前卖(全部买得到的涨停股,次日开盘买):")
    print(pd.DataFrame(sell).to_string(index=False))

    (C.ROOT / "docs" / "research" / "round17_sentiment_timing.json").write_text(json.dumps(
        {"samples": int(len(f)), "days": int(len(day)), "univariate": uni.to_dict("records"), "states": rows, "ml_timing": ml,
         "accounts": acct, "sell_on_sentiment": sell}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
