"""模拟仓:从 2026-11-11 起,用定稿的模型逐日买卖,一直跑到数据的最后一天。

这段时间在回测期(到 2026-10-31)之后,模型和规则都没见过,也没有因为它改过任何东西。
两个账户各自独立,初始资金都是 100 万元:

  连板评分(机器学习版,网站默认版本)
    信号日收盘后取评分最高的 5 只(评分不低于 80),次日开盘买;每只 20%,最多 5 只;
    连板不破就拿着,断板当天尾盘卖;情绪为"冷"的日子不开新仓。用的是 pipeline/sim.py,和测算期、回测期完全一样。

  底部放量(B20,一律拿 20 天)
    信号日:收盘涨 5% 以上、成交量不低于前 5 天均量的 1.5 倍、前一天没涨停。
    次日盘中越过信号日最高价时买,成交价取开盘价和信号日最高价里较高的那个;模型预测值过门槛(训练期前 10%)才买。
    每笔用前一天收盘后总资产的 2%,按 100 股一手向下取整,不限只数,现金用完为止,同一只不重复持有。
    买入后第 20 个交易日收盘卖(停牌日不算;收盘封死跌停就顺延)。
    模型只用 2023-01-01 之前已卖出的交易训练(随机种子 0),和回测期第一次正式运行用的是同一个。

真实成本(两个账户都按这个记账,连板账户沿用 sim.py 的口径):
  佣金买卖各万分之 2.5,底部放量账户单笔不足 5 元按 5 元收;过户费买卖各十万分之 1(底部放量账户);
  印花税卖出时收 0.05%;滑点买卖各 0.2%(买价上浮、卖价下浮)。
没卖出的持仓按数据最后一天的收盘价估值。

用法: python -m research.paper_live
输出: docs/live/ 下的 summary.json、每个账户的逐日净值和交易记录
"""
from __future__ import annotations

import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from pipeline import config as C
from pipeline import sim
from pipeline.db import connect
from pipeline.sentiment import add_sentiment
from pipeline.train_final import load_models
from research import round20_exit_study as r20
from research.holdout_run import pick
from research.round18_bottom_model import PARAMS, build_trades

START = pd.Timestamp("2026-11-11")
TRAIN_END = pd.Timestamp(C.HOLDOUT_START)
REASON = "上线后的模拟仓(2026-11-11 起),模型已定稿,不据此修改任何东西"
OUT = C.ROOT / "docs" / "live"
CASH0 = 1_000_000.0
STAKE = 0.02
HOLD = 20
COMMISSION, MIN_COMMISSION, TRANSFER = C.COMMISSION, 5.0, 0.00001
RANK_FEATS = [f"{f}__rk" for f in r20.STOCK_FEATS]


def stamp(d) -> float:
    return C.STAMP_DUTY_NEW if pd.Timestamp(d) >= pd.Timestamp(C.STAMP_DUTY_CUT_DATE) else C.STAMP_DUTY_OLD


def fee(amount: float, sell: bool, d) -> float:
    return max(MIN_COMMISSION, amount * COMMISSION) + amount * TRANSFER + (amount * stamp(d) if sell else 0.0)


def bottom_account(last_day: pd.Timestamp) -> dict:
    stop = last_day + pd.Timedelta(days=1)
    r, _, n_ev = build_trades(True, REASON, stop, keep_open=True)
    T0 = r[r["exit"].str.startswith("C")].reset_index(drop=True)

    # 一、训练:和回测期第一次正式运行完全一样(只用 2023 年以前已卖出的交易,种子 0)
    r20.K = 26
    # 取价格路径的截止日用回测期第一次正式运行的 2026-11-01:如果截在 2023-01-01,2022 年 11 月底买入、
    # 12 月底就卖出的交易会因为"看不到买入后第 25 天"被丢掉,训练样本就和回测期用的不一样了
    tr_T = T0[T0["buy_date"] <= pd.Timestamp(C.HOLDOUT_END)].reset_index(drop=True)
    P = r20.load_paths(tr_T, True, REASON, pd.Timestamp(C.HOLDOUT_END) + pd.Timedelta(days=1))
    keep = P["ok"]
    tr_T = tr_T[keep].reset_index(drop=True)
    P = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in P.items()}
    S = r20.Sim(P)
    ret, day = S.run("无", "无", "无", "无", 20)
    tr_T = tr_T.assign(ret=ret, sell_date=P["dates"][S.rows, day].astype("datetime64[ns]"))
    for f in r20.STOCK_FEATS:
        tr_T[f"{f}__rk"] = tr_T.groupby("buy_date")[f].rank(pct=True)
    tr = (tr_T["sell_date"] < TRAIN_END).to_numpy()
    y = tr_T["ret"].clip(-0.15, 0.30)
    n_day = tr_T.groupby("buy_date")["ret"].transform("size")
    y_rel = y - tr_T.groupby("buy_date")["ret"].transform(lambda s: s.clip(-0.15, 0.30).mean())
    ps = PARAMS | {"random_state": 0}
    mdl = HistGradientBoostingRegressor(**ps).fit(tr_T[r20.STOCK_FEATS].astype(float)[tr], y[tr])
    m5 = tr & (n_day >= 5).to_numpy()
    rk = HistGradientBoostingRegressor(**ps).fit(tr_T[r20.STOCK_FEATS + RANK_FEATS].astype(float)[m5], y_rel[m5])
    thr = float(np.quantile(mdl.predict(tr_T[r20.STOCK_FEATS].astype(float)[tr]), 0.90))
    ref = json.loads((C.ROOT / "docs" / "holdout" / "bottom_result_run1.json").read_text(encoding="utf-8"))
    thr_ref = ref["results"]["B20"]["0"]["门槛"]
    print(f"[底部放量] 训练样本 {int(tr.sum())} 笔;门槛 {thr:.5f}(回测期第一次正式运行是 {thr_ref},应该一致)")

    # 二、模拟仓期间的信号
    live = T0[T0["buy_date"] >= START].copy()
    for f in r20.STOCK_FEATS:
        live[f"{f}__rk"] = T0.groupby("buy_date")[f].rank(pct=True).reindex(live.index)
    live["pred"] = mdl.predict(live[r20.STOCK_FEATS].astype(float))
    live["rk"] = rk.predict(live[r20.STOCK_FEATS + RANK_FEATS].astype(float))
    sel = live[live["pred"] >= thr].sort_values(["buy_date", "rk"], ascending=[True, False]).reset_index(drop=True)
    print(f"[底部放量] 模拟仓期间触发的信号 {len(live)} 个,过门槛 {len(sel)} 个,买入日 {sel['buy_date'].nunique()} 天")

    # 三、逐日记账(不复权价 + 复权因子处理除权)
    # 数据库连接要在上面的 build_trades / load_paths 都关掉之后再开,否则它们改不了临时目录的设置
    con = connect(True, REASON)
    codes = sorted(sel["code"].unique())
    bars = con.execute("""
        select date, code, open, high, close, coalesce(hfq_factor, 1) as f, is_limit_down,
               lag(high) over (partition by code order by date) * lag(coalesce(hfq_factor, 1)) over (partition by code order by date) as prev_high_adj
        from bars where date >= ? - interval 10 day and date <= ? and code in (select unnest(?))
    """, [START, last_day, codes]).df()
    bars["date"] = pd.to_datetime(bars["date"])
    names = dict(con.execute("select code, name from stocks").fetchall())
    cal = [pd.Timestamp(d) for (d,) in con.execute("select date from market where date >= ? and date <= ? order by date", [START, last_day]).fetchall()]
    by_code = {c: g.set_index("date") for c, g in bars.groupby("code")}

    cash, pos, trades, daily = CASH0, {}, [], []
    eq_prev = CASH0
    sel_by_day = {d: g for d, g in sel.groupby("buy_date")}
    for d in cal:
        # 盘中:买入(只用开盘前就有的现金,金额按昨天收盘后的总资产算)
        for x in (sel_by_day[d].itertuples() if d in sel_by_day else []):
            g = by_code[x.code]
            b = g.loc[d]
            buy_raw = max(b["open"], b["prev_high_adj"] / b["f"]) * (1 + C.SLIPPAGE)
            if x.code in pos:
                trades.append({"代码": x.code, "名称": names.get(x.code, ""), "信号日": str(x.day1.date()), "买入日": str(d.date()), "状态": "跳过",
                               "备注": "已经持有"})
                continue
            budget = min(STAKE * eq_prev, cash)
            shares = int(budget / (buy_raw * (1 + COMMISSION)) // 100) * 100
            if shares <= 0:
                why = "现金用完(仓位已满)" if cash < STAKE * eq_prev else "股价太高,2% 的资金不够买一手"
                trades.append({"代码": x.code, "名称": names.get(x.code, ""), "信号日": str(x.day1.date()), "买入日": str(d.date()), "状态": "跳过",
                               "备注": why})
                continue
            amt = shares * buy_raw
            cost = amt + fee(amt, False, d)
            cash -= cost
            k = list(g.index).index(d)
            pos[x.code] = {"shares": shares, "buy_raw": buy_raw, "f0": b["f"], "cost": cost, "buy_date": d, "signal": x.day1,
                           "due": g.index[k + HOLD] if k + HOLD < len(g) else None, "k": k, "pred": x.pred}
        # 收盘:到期的卖出(封死跌停顺延)
        for c in list(pos):
            p, g = pos[c], by_code[c]
            if d not in g.index or p["due"] is None or d < p["due"]:
                continue
            b = g.loc[d]
            if b["is_limit_down"]:
                continue
            sell_raw = b["close"] * (1 - C.SLIPPAGE)
            sh = p["shares"] * b["f"] / p["f0"]                     # 期间除权的话股数按复权因子折算
            amt = sh * sell_raw
            proceeds = amt - fee(amt, True, d)
            cash += proceeds
            trades.append({"代码": c, "名称": names.get(c, ""), "信号日": str(p["signal"].date()), "买入日": str(p["buy_date"].date()),
                           "买入价": round(p["buy_raw"], 3), "股数": p["shares"], "买入金额": round(p["cost"], 2), "卖出日": str(d.date()),
                           "卖出价": round(sell_raw, 3), "卖出所得": round(proceeds, 2), "盈亏": round(proceeds - p["cost"], 2),
                           "收益率%": round((proceeds / p["cost"] - 1) * 100, 2), "状态": "已卖出", "备注": ""})
            del pos[c]
        value = 0.0
        for c, p in pos.items():
            g = by_code[c]
            b = g.loc[:d].iloc[-1]                                 # 停牌日沿用最后一个收盘价
            value += p["shares"] * b["f"] / p["f0"] * b["close"]
        eq = cash + value
        daily.append({"date": str(d.date()), "equity": round(eq, 2), "cash": round(cash, 2), "n_pos": len(pos), "exposure%": round(value / eq * 100, 1)})
        eq_prev = eq
    for c, p in pos.items():
        g = by_code[c]
        b = g.iloc[-1]
        val = p["shares"] * b["f"] / p["f0"] * b["close"]
        held = len(g.loc[p["buy_date"]:]) - 1
        trades.append({"代码": c, "名称": names.get(c, ""), "信号日": str(p["signal"].date()), "买入日": str(p["buy_date"].date()),
                       "买入价": round(p["buy_raw"], 3), "股数": p["shares"], "买入金额": round(p["cost"], 2), "卖出日": None,
                       "卖出价": None, "卖出所得": None, "盈亏": round(val - p["cost"], 2), "收益率%": round((val / p["cost"] - 1) * 100, 2),
                       "状态": "持有中", "备注": f"已拿 {held} 个交易日,按 {b.name.date()} 收盘价估值(未扣卖出费用)"})
    con.close()
    return {"daily": daily, "trades": trades, "signals": int(len(live)), "selected": int(len(sel)), "threshold": thr, "threshold_ref": thr_ref}


def streak_account(last_day: pd.Timestamp) -> dict:
    rule, ml = load_models()
    con = connect(True, REASON)
    sig_start = START - pd.Timedelta(days=7)
    f = con.execute("select * from features_all where date >= ? and date <= ? order by date, code", [sig_start, last_day]).df()
    market = add_sentiment(con.execute("select * from market_all where date <= ? order by date", [last_day]).df())
    f["date"], market["date"] = pd.to_datetime(f["date"]), pd.to_datetime(market["date"])
    f = f.merge(market[["date", "sentiment", "tier"]], on="date", how="left")
    f["s_ml"] = ml.score(f)
    prev_day = market["date"][market["date"] < START].iloc[-1]
    # sim.run 在第 k 天买第 k-1 天的名单,所以日历要从 11-10 开始(那天只出名单,不交易)
    cal = [d for d in market["date"] if prev_day <= d <= last_day]
    p = pick(f[f["date"] >= prev_day], "s_ml")                    # 11-10 收盘后的名单决定 11-11 买什么
    bars = con.execute("""
        select date, code, open, close, hfq_factor, limit_c, is_limit_up, open_at_limit, open_at_down, is_limit_down
        from bars where date >= ? and date <= ? and code in (select unnest(?))
    """, [prev_day, last_day, sorted(p["code"].unique())]).df()
    bars["date"] = pd.to_datetime(bars["date"])
    tiers = dict(zip(market["date"], market["tier"]))
    daily, trades = sim.run(p[["date", "code", "rank"]], bars, cal, tiers, use_gate=True)
    names = dict(con.execute("select code, name from stocks").fetchall())
    con.close()
    trades["名称"] = trades["code"].map(names)
    hit = f[(f["date"] >= prev_day) & (f["date"] < last_day) & f["hit"].notna()].copy()
    hit["hit"] = hit["hit"].astype(float)
    pk = pick(hit, "s_ml")
    print(f"[连板评分] 名单 {len(p)} 只(信号日 {p['date'].nunique()} 天);已知次日结果的 {pk['hit'].notna().sum()} 只,命中率 "
          f"{pk['hit'].mean() * 100:.1f}%,同期全部涨停股连板率 {hit['hit'].mean() * 100:.1f}%")
    d = daily.assign(date=daily["date"].dt.strftime("%Y-%m-%d"))
    return {"daily": d.to_dict("records"), "trades": trades.assign(**{c: trades[c].astype(str) for c in trades.columns if "date" in c}).to_dict("records"),
            "picks": int(len(p)), "hit_rate": round(float(pk["hit"].mean() * 100), 1) if len(pk) else None,
            "base_hit_rate": round(float(hit["hit"].mean() * 100), 1) if len(hit) else None}


def index_ret(path, a, b) -> float:
    d = pd.read_csv(path) if str(path).endswith(".csv") else pd.read_parquet(path)
    s = d.assign(date=pd.to_datetime(d["date"])).set_index("date")["close"].astype(float)
    return round(float(s[s.index <= b].iloc[-1] / s[s.index < a].iloc[-1] - 1) * 100, 2)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 40)
    con = connect(True, REASON)
    last_day = pd.Timestamp(con.execute("select max(date) from market").fetchone()[0])
    con.close()
    print(f"模拟仓区间:{START.date()} 至 {last_day.date()}(数据的最后一天)")
    out = {"run_at": datetime.now().isoformat(timespec="seconds"), "period": [str(START.date()), str(last_day.date())], "cash0": CASH0}
    out["bottom"] = bottom_account(last_day)
    out["streak"] = streak_account(last_day)
    out["bench"] = {"中证 1000": index_ret(C.DATA / "index_pub" / "sh000852.parquet", START, last_day),
                    "沪深 300": index_ret(C.DATA / "hs300.csv", START, last_day)}

    OUT.mkdir(parents=True, exist_ok=True)
    for k in ("bottom", "streak"):
        pd.DataFrame(out[k]["daily"]).to_csv(OUT / f"{k}_daily.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(out[k]["trades"]).to_csv(OUT / f"{k}_trades.csv", index=False, encoding="utf-8-sig")
    (OUT / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    for k, name in (("bottom", "底部放量 B20"), ("streak", "连板评分(机器学习版)")):
        d = pd.DataFrame(out[k]["daily"])
        t = pd.DataFrame(out[k]["trades"])
        e = d["equity"].astype(float)
        print(f"\n===== {name} =====")
        print(f"期末总资产 {e.iloc[-1]:,.0f} 元,收益 {(e.iloc[-1] / CASH0 - 1) * 100:+.2f}%,最大回撤 {(e / e.cummax() - 1).min() * 100:.2f}%")
        print(t.to_string(index=False) if len(t) else "没有交易")
    print(f"\n同期指数:{out['bench']}")
    print("已写入", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
