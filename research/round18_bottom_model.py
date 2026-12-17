"""第 2 步第十八轮:给"底部放量阳线"专门训练一个模型。(只用测算期 2016 至 2022 年)

第十六轮只用 12 个指标粗略排了个序。这一轮正经训练:
  样本放宽  信号日:涨 5% 以上的阳线(含涨停)、成交量 ≥ 前 5 天均量的 1.5 倍、前一天没涨停。
            "倍量""光头""底部"不再当硬条件,全部变成指标,让模型自己学哪种好。
  买入      第 2 天价格越过信号日最高价时买,成交价 = max(开盘价, 信号日最高价);开盘就在涨停价的买不到。
  卖出      两种分别训练:
            A 原版:+20%、+30% 各卖三分之一;放量上影、放量阴线或收盘破 5 日线清仓(第十六轮里亏得最少的)
            C 收盘跌破信号阳线开盘价止损,否则拿满 10 天
  指标      37 个:阳线形态、量能、位置(离高点多远、涨了多少、离均线多远、波动)、市值、板块、市场情绪、买入时的跳空幅度
  模型      梯度提升树回归,参数事先定死(深度 4、学习率 0.05、300 轮、叶子至少 200 个样本),预测每笔交易的收益
  检验      逐年滚动:预测 2019 年只用 2019 年之前已经卖出的交易训练,依此类推到 2022 年
  选股门槛  用训练期预测值的分位数定(前 20% / 10% / 5%),不看测试年;另试"每天只做预测值最高的 3 只"

输出: docs/research/round18_bottom_model.json
用法: python -m research.round18_bottom_model
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from pipeline import config as C
from pipeline.db import connect
from research.round12_two_board_confirm import COST, H, portfolio
from research.round16_double_volume_tuned import EXITS, run_exit
from research.round17_sentiment_timing import day_features

USE_EXITS = {"A 原版(破 5 日线等)": EXITS[0], "C 阳线开盘价止损+拿 10 天": EXITS[2]}
TEST_YEARS = (2019, 2020, 2021, 2022)
PARAMS = dict(max_depth=4, learning_rate=0.05, max_iter=300, min_samples_leaf=200, l2_regularization=1.0, random_state=0)

STOCK = {"zt": "信号日是否涨停", "ret1": "信号日涨幅", "shadow": "上影线", "low_shadow": "下影线", "gap1": "信号日开盘跳空",
         "vr_prev": "量比前一天", "vr5": "量比前 5 天均量", "vr20": "量比前 20 天均量", "turnover": "换手率",
         "pos250_pre": "离一年高点的位置", "pos60_pre": "离 60 日高点的位置", "ret5_pre": "此前 5 日涨幅", "ret20_pre": "此前 20 日涨幅",
         "ret60_pre": "此前 60 日涨幅", "ret120_pre": "此前 120 日涨幅", "vs_high60": "收盘相对 60 日最高", "vs_ma20": "收盘相对 20 日线",
         "vs_ma60": "收盘相对 60 日线", "vol20": "此前 20 日波动", "range20": "此前 20 日振幅(平台有多窄)", "ups20": "此前 20 日涨停次数",
         "ln_mv": "流通市值(对数)", "ln_amt": "成交额(对数)", "sec_vr": "板块成交额放大倍数", "sec_ret1": "板块当天涨幅",
         "sec_events": "同板块当天同类信号数", "mkt_events": "全市场当天同类信号数", "gap2": "买入时相对信号日最高价的跳空"}
MARKET = {"sentiment": "情绪分", "sent_chg1": "情绪分比昨天的变化", "prev_up_cont": "昨日涨停股今日连板率", "prev_up_ret_ma3": "昨日涨停股收益 3 日平均",
          "streak2_share": "连板股占涨停的比例", "max_streak": "最高连板数", "up_share": "涨停家数占比", "broken_ratio": "炸板比例",
          "mkt_ret5": "近 5 日全市场涨跌", "mkt_ret20": "近 20 日全市场涨跌"}
NAMES = STOCK | MARKET
FEATS = list(NAMES)


def stat(d: pd.DataFrame) -> dict:
    if len(d) == 0:
        return {"笔数": 0, "净收益%": None, "中位数%": None, "胜率%": None}
    return {"笔数": len(d), "净收益%": round((d["ret"].mean() - COST) * 100, 2), "中位数%": round((d["ret"].median() - COST) * 100, 2),
            "胜率%": round((d["ret"] > COST).mean() * 100, 1)}


def build_trades(allow_holdout: bool = False, reason: str = "", stop=None, keep_open: bool = False) -> tuple[pd.DataFrame, list, int]:
    """找出全部信号、算出每笔交易的收益。返回 (交易表, 2019 年起的交易日历, 信号数)。

    默认只读测算期。allow_holdout=True 只给正式回测脚本(research/bottom_holdout.py)用,必须写明 reason;
    stop 是"卖出日必须早于这一天",默认是回测期的起点。
    """
    stop = np.datetime64(pd.Timestamp(stop), "D") if stop is not None else H
    con = connect(allow_holdout, reason)
    con.execute(f"set temp_directory = '{(C.DATA / 'duck_tmp').as_posix()}'; set memory_limit = '1400MB'; set threads = 2")
    m, _ = day_features(con.execute("select * from market order by date").df())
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
        select date, code, eligible, is_limit_up, streak, close / preclose - 1 as ret1, open / preclose - 1 as gap1, turnover, amount,
               (high - greatest(open, close)) / preclose as shadow, (least(open, close) - low) / preclose as low_shadow,
               case when turnover > 0 then close * volume * 100 / (turnover / 100) end as float_mv,
               volume / coalesce(hfq_factor, 1) as av, close * coalesce(hfq_factor, 1) as ac
        from bars
    """)
    con.execute(f"""
        create temp table evt as
        with y as (
            select *, lag(av) over w as pv,
                   avg(av) over (partition by code order by date rows between 5 preceding and 1 preceding) as v5,
                   avg(av) over (partition by code order by date rows between 20 preceding and 1 preceding) as v20,
                   lag(streak) over w as prev_streak, lead(date) over w as day2, lag(ac) over w as pc,
                   max(ac) over (partition by code order by date rows between 250 preceding and 1 preceding) as hi250,
                   max(ac) over (partition by code order by date rows between 60 preceding and 1 preceding) as hi60,
                   max(ac) over (partition by code order by date rows between 20 preceding and 1 preceding) as hi20,
                   min(ac) over (partition by code order by date rows between 20 preceding and 1 preceding) as lo20,
                   avg(ac) over (partition by code order by date rows between 19 preceding and current row) as ma20,
                   avg(ac) over (partition by code order by date rows between 59 preceding and current row) as ma60,
                   stddev(ret1) over (partition by code order by date rows between 20 preceding and 1 preceding) as vol20,
                   sum(is_limit_up::int) over (partition by code order by date rows between 20 preceding and 1 preceding) as ups20,
                   lag(ac, 6) over w as c6, lag(ac, 21) over w as c21, lag(ac, 61) over w as c61, lag(ac, 121) over w as c121
            from x window w as (partition by code order by date)
        )
        select date as day1, code, is_limit_up as zt, ret1, shadow, low_shadow, gap1, av / pv as vr_prev, av / v5 as vr5, av / v20 as vr20, turnover,
               pc / hi250 as pos250_pre, pc / hi60 as pos60_pre, pc / c6 - 1 as ret5_pre, pc / c21 - 1 as ret20_pre, pc / c61 - 1 as ret60_pre,
               pc / c121 - 1 as ret120_pre, ac / hi60 as vs_high60, ac / ma20 - 1 as vs_ma20, ac / ma60 - 1 as vs_ma60, vol20,
               hi20 / lo20 - 1 as range20, ups20, ln(float_mv) as ln_mv, ln(amount) as ln_amt
        from y
        where eligible and date >= date '{C.RESEARCH_START}' and coalesce(prev_streak, 0) = 0 and ret1 >= 0.05 and ac > pc
          and av >= 1.5 * v5 and pv > 0 and day2 is not null
    """)
    ev = con.execute("""
        select e.*, substr(i.industry_code, 1, 2) as l1, s.sec_vr, k.sec_ret1
        from evt e asof left join industry_hist i on e.code = i.code and e.day1 >= i.start_date
        left join sec s on s.date = e.day1 and s.l1 = substr(i.industry_code, 1, 2)
        left join sector k on k.date = e.day1 and k.l1 = substr(i.industry_code, 1, 2)
    """).df()
    ev["day1"] = pd.to_datetime(ev["day1"])
    # 数据库返回的行顺序每次可能不同,而模型训练时"留一成样本提前停止"是按行的位置抽的,
    # 不固定顺序的话同一份代码两次跑出来的模型会不一样。这里固定成按代码、日期排。
    ev = ev.sort_values(["code", "day1"]).reset_index(drop=True)
    ev["sec_events"] = ev.groupby(["day1", "l1"])["code"].transform("size")
    ev["mkt_events"] = ev.groupby("day1")["code"].transform("size")
    ev = ev.merge(m[["date"] + list(MARKET)].rename(columns={"date": "day1"}), on="day1", how="left")
    cal = [d for d in m["date"] if d >= pd.Timestamp("2019-01-01")]
    print(f"信号日事件 {len(ev)} 次(涨 5% 以上的放量阳线,前一天没涨停)")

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
            a = {"ao": g["ao"].to_numpy(), "ac": acs.to_numpy(), "ah": g["ah"].to_numpy(), "ma5": acs.rolling(5).mean().to_numpy(),
                 "vr": (av / av.rolling(5).mean().shift(1)).fillna(0).to_numpy(),
                 "shadow": g["shadow"].to_numpy(), "yin": g["yin"].to_numpy(), "down": g["is_limit_down"].to_numpy()}
            dates = g["date"].to_numpy().astype("datetime64[D]")
            ol = g["open_at_limit"].to_numpy()
            n = len(dates)
            for e in ev_by[c].itertuples():
                i1 = int(np.searchsorted(dates, np.datetime64(e.day1, "D")))
                it = i1 + 1
                if it >= n or ol[it] or a["ah"][it] <= a["ah"][i1]:
                    continue
                trig = a["ah"][i1]
                buy = max(a["ao"][it], trig)
                for xn, x in USE_EXITS.items():
                    out = run_exit(x, it, buy, a["ao"][i1], a, n)
                    if out is None and keep_open:
                        # 模拟仓用:买入日就是数据最后一天,还没有任何卖出的机会;只记下信号和买入,收益留空
                        recs.append((e.Index, xn, pd.Timestamp(dates[it]), pd.NaT, np.nan, buy / trig - 1))
                        continue
                    if out is None or dates[out[0]] >= stop:
                        continue
                    recs.append((e.Index, xn, pd.Timestamp(dates[it]), pd.Timestamp(dates[out[0]]), out[1], buy / trig - 1))
        del bars
    con.close()
    r = pd.DataFrame(recs, columns=["ev", "exit", "buy_date", "sell_date", "ret", "gap2"]).join(ev, on="ev")
    r["year"] = r["buy_date"].dt.year
    r["zt"] = r["zt"].astype(float)
    r = r.sort_values(["exit", "code", "buy_date"]).reset_index(drop=True)
    return r, cal, len(ev)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_colwidth", 40)
    r, cal, n_ev = build_trades()

    result = {"events": int(n_ev), "n_features": len(FEATS), "by_exit": {}}
    for xn in USE_EXITS:
        d = r[r["exit"] == xn].reset_index(drop=True)
        X = d[FEATS].astype(float)
        parts, imps = [], []
        for y in TEST_YEARS:
            tr = (d["sell_date"] < pd.Timestamp(f"{y}-01-01")).to_numpy()
            te = (d["year"] == y).to_numpy()
            mdl = HistGradientBoostingRegressor(**PARAMS).fit(X[tr], d["ret"].clip(-0.15, 0.30)[tr])
            t = d[te].copy()
            t["pred"] = mdl.predict(X[te])
            ptr = mdl.predict(X[tr])
            for q in (80, 90, 95):
                t[f"q{q}"] = t["pred"] >= np.quantile(ptr, q / 100)
            parts.append(t)
            pi = permutation_importance(mdl, X[te], d["ret"].clip(-0.15, 0.30)[te], n_repeats=3, random_state=0, scoring="neg_mean_squared_error")
            imps.append(pi.importances_mean)
        t = pd.concat(parts).reset_index(drop=True)
        ic = t["pred"].corr(t["ret"], method="spearman")
        ic_y = {int(y): round(g["pred"].corr(g["ret"], method="spearman"), 3) for y, g in t.groupby("year")}
        print(f"\n================ 卖法 {xn} ================")
        print(f"测试期(2019 至 2022)交易 {len(t)} 笔,全部都做:{stat(t)};预测值和实际收益的排序相关 {ic:.3f},逐年 {ic_y}")

        t["decile"] = t.groupby("year")["pred"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False)) + 1
        dec = pd.DataFrame([{"预测值分组(1 最低,10 最高)": k, **stat(g)} for k, g in t.groupby("decile")])
        print("按预测值分十组(每年各自分组,事后看,用来判断模型有没有排序能力):")
        print(dec.to_string(index=False))

        sel_rows, ports = [], []
        t["top3"] = t.groupby("buy_date")["pred"].rank(ascending=False, method="first") <= 3
        choices = {"训练期前 20% 的门槛": t["q80"], "训练期前 10% 的门槛": t["q90"], "训练期前 5% 的门槛": t["q95"],
                   "每天预测值最高的 3 只": t["top3"], "每天最高 3 只且过前 20% 门槛": t["top3"] & t["q80"]}
        for name, mask in choices.items():
            g = t[mask]
            row = {"选法": name, **stat(g)}
            for y, gg in g.groupby("year"):
                row[str(y)] = round((gg["ret"].mean() - COST) * 100, 2)
            row["为正年数"] = sum(1 for y in TEST_YEARS if row.get(str(y), -1) is not None and row.get(str(y), -1) > 0)
            p = portfolio(g, cal) if len(g) else {}
            row |= {"账户累计%": p.get("累计%"), "账户最大回撤%": p.get("最大回撤%"), "账户成交笔数": p.get("成交笔数")}
            sel_rows.append(row)
            ports.append({"选法": name, **p})
        sel = pd.DataFrame(sel_rows)
        print("\n真正能用的选法(门槛只用训练期的数据定):")
        print(sel.to_string(index=False))
        print("\n账户逐年(每只 20%、最多 5 只):")
        print(pd.DataFrame(ports)[["选法", "累计%", "最大回撤%", "成交笔数", "2019", "2020", "2021", "2022"]].to_string(index=False))

        imp = pd.DataFrame({"指标": [NAMES[f] for f in FEATS], "重要度": np.mean(imps, axis=0)})
        imp["重要度"] = (imp["重要度"] / imp["重要度"].clip(lower=0).sum() * 100).round(1)
        imp = imp.sort_values("重要度", ascending=False)
        # 方向:该指标最高三成和最低三成的样本,实际净收益差多少
        dirs = []
        for fcol in [f for f in FEATS if NAMES[f] in set(imp.head(10)["指标"])]:
            lo, hi = t[fcol].quantile(0.3), t[fcol].quantile(0.7)
            dirs.append({"指标": NAMES[fcol], "最低三成%": round((t[t[fcol] <= lo]["ret"].mean() - COST) * 100, 2),
                         "最高三成%": round((t[t[fcol] >= hi]["ret"].mean() - COST) * 100, 2)})
        imp10 = imp.head(10).merge(pd.DataFrame(dirs), on="指标", how="left")
        print("\n模型最看重的 10 个指标(打乱该指标后预测变差多少,占比%),以及该指标高低两头的实际净收益:")
        print(imp10.to_string(index=False))

        result["by_exit"][xn] = {"test_trades": int(len(t)), "all": stat(t), "ic": round(float(ic), 3), "ic_by_year": ic_y,
                                 "deciles": dec.to_dict("records"), "selections": sel.to_dict("records"), "importance_top10": imp10.to_dict("records")}

    (C.ROOT / "docs" / "research" / "round18_bottom_model.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
