"""把底部放量阳线模型 v1(定稿规格 + 三次修订)在测算期的结果导出给网站。(只用测算期;检验年份 2019 至 2022)

2026-11-17 审查后改过:
  账户改用 pipeline/bottom_account.py(逐日盯市、卖出的钱次日才能用);
  加上基准:主板等权指数,以及"基准账户"(同样的日子、同样的金额买等权指数,不扣成本);
  每笔交易加上相对等权指数的超额;5 个种子的范围取自 research/bottom_eval.py 的结果。
先跑 python -m research.bottom_eval,再跑这个脚本。

导出的都是"过去的检验结果",不是每日实时信号。
输出: site/public/data/bottom.json、site/public/data/bottom_trades_<编号>.json
用法: python -m research.bottom_export
"""
from __future__ import annotations

import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from pipeline import config as C
from pipeline.bottom_account import run_account, summarize
from pipeline.db import connect
from research import round20_exit_study as r20
from research.round12_two_board_confirm import COST
from research.round18_bottom_model import PARAMS, TEST_YEARS, build_trades
from research.round19_bottom_model_robust import walk
from research.round23_account_selection import CANDS
from research.round24_within_day_ranker import rank_walk

r20.K = 61
STAKE = 0.02
MKT = "__mkt__"
EXIT_TEXT = {
    "B20": ["买入后第 20 个交易日收盘卖,不止损", "Sell at the close 20 trading days after entry; no stop"],
    "B10": ["买入后第 10 个交易日收盘卖,不止损", "Sell at the close 10 trading days after entry; no stop"],
    "M5": ["涨 20%、30% 各卖三分之一;收盘跌破 5 日线或出现放量阴线,当天尾盘清仓", "Sell a third at +20% and +30%; exit at the close on a break below the 5-day average or a high-volume down day"],
    "M10": ["收盘跌破 10 日线或出现放量阴线,当天尾盘清仓", "Exit at the close on a break below the 10-day average or a high-volume down day"],
}
NAME = {"B20": ["拿 20 天", "Hold 20 days"], "B10": ["拿 10 天", "Hold 10 days"], "M5": ["破 5 日线或放量阴 + 分批止盈", "5-day line + scale-out"],
        "M10": ["破 10 日线或放量阴", "10-day line"]}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ev_path = C.ROOT / "docs" / "research" / "bottom_eval.json"
    seeds = json.loads(ev_path.read_text(encoding="utf-8"))
    r, cal, n_ev = build_trades()
    T = r[r["exit"].str.startswith("C")].reset_index(drop=True)
    P = r20.load_paths(T)
    keep = P["ok"]
    T = T[keep].reset_index(drop=True)
    P = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in P.items()}
    S = r20.Sim(P)
    T["c0"] = P["c"][:, 0]
    for f in r20.STOCK_FEATS:
        T[f"{f}__rk"] = T.groupby("buy_date")[f].rank(pct=True)
    cal19 = [d for d in cal if d.year >= 2019]
    dates = [str(d.date()) for d in cal19]
    con = connect()
    names = dict(con.execute("select code, name from stocks").fetchall())
    m = con.execute("select date, mkt_ret from market where date >= date '2018-12-01' order by date").df()
    m["date"] = pd.to_datetime(m["date"])
    idx = pd.Series((1 + m["mkt_ret"].fillna(0)).cumprod().to_numpy(), index=m["date"])
    prev_day = dict(zip(m["date"].iloc[1:], m["date"].iloc[:-1]))
    idx19 = idx.reindex(cal19)
    ew = idx19 / idx.reindex([prev_day[cal19[0]]]).iloc[0]
    hs = pd.read_csv(C.DATA / "hs300.csv")
    hs["date"] = pd.to_datetime(hs["date"])
    hs = hs[(hs["date"] >= cal19[0]) & (hs["date"] <= cal19[-1])].set_index("date")["close"]  # 只取测算期内的日期
    hs_n = (hs / hs.iloc[0]).reindex(cal19).ffill()

    out_dir = C.ROOT / "site" / "public" / "data"
    cands = {}
    for cname, key in CANDS.items():
        cid = cname.split()[0]
        ret, day = S.run(*key)
        d = T.assign(ret=ret, sell_date=P["dates"][S.rows, day].astype("datetime64[ns]"), hold_days=day)
        w = walk(d, r20.STOCK_FEATS, PARAMS)
        w = w.merge(d[["code", "buy_date"]].assign(rk=rank_walk(d)), on=["code", "buy_date"], how="left")
        w = w[w["sell_date"].isin(cal19) & w["buy_date"].isin(cal19)].copy()
        w["b0"] = w["buy_date"].map(prev_day)
        w["mk"] = idx.reindex(w["sell_date"]).to_numpy() / idx.reindex(w["b0"]).to_numpy() - 1
        g = w[w["q90"]].sort_values(["buy_date", "rk"], ascending=[True, False]).reset_index(drop=True)

        px = con.execute("""select date, code, close * coalesce(hfq_factor, 1) as ac from bars
                            where date >= date '2018-12-20' and code in (select unnest(?))""", [sorted(g["code"].unique())]).df()
        px["date"] = pd.to_datetime(px["date"])
        marks = px.pivot(index="date", columns="code", values="ac").reindex(cal19).ffill()
        marks[MKT] = idx19.to_numpy()
        buy_close = marks.to_numpy()[[cal19.index(b) for b in g["buy_date"]], marks.columns.get_indexer(g["code"])]
        a = run_account(g.assign(mark_id=g["code"], mark_base=buy_close / g["c0"].to_numpy()), cal19, marks, STAKE, COST)
        b = run_account(g.assign(ret=g["mk"], mark_id=MKT, mark_base=idx.reindex(g["b0"]).to_numpy()), cal19, marks, STAKE, 0.0)
        sa, sb = summarize(a["curve"]), summarize(b["curve"])
        taken = a["taken"]

        tiers = []
        for label, col in (("10", "q90"), ("5", "q95"), ("2.5", "q97.5")):
            x = g[g[col]]
            ys = {str(y): round(float((xx["ret"].mean() - COST) * 100), 2) for y, xx in x.groupby("year")}
            tiers.append({"tier": label, "n": int(len(x)), "net": round(float((x["ret"].mean() - COST) * 100), 2),
                          "median": round(float((x["ret"].median() - COST) * 100), 2), "win": round(float((x["ret"] > COST).mean() * 100), 1),
                          "loss10": round(float((x["ret"] < -0.10).mean() * 100), 1), "years": ys, "pos_years": sum(v > 0 for v in ys.values()),
                          "mkt": round(float(x["mk"].mean() * 100), 2), "excess_net": round(float((x["ret"] - x["mk"]).mean() - COST) * 100, 2)})
        s5 = seeds["summary"][cid]
        rng3 = lambda k: [s5[k]["med"], s5[k]["min"], s5[k]["max"]]  # noqa: E731
        cands[cid] = {
            "name": NAME[cid], "exit": EXIT_TEXT[cid], "all_n": int(len(w)), "all_net": round(float((w["ret"].mean() - COST) * 100), 2), "tiers": tiers,
            "account": {**sa, "n": int(taken.sum()), "taken_share": round(float(taken.mean()) * 100, 0), "expo": round(float(a["expo"].mean()) * 100, 0),
                        "turnover": round(a["turnover"] / 4, 1)},
            "bench": sb,
            "vs_market": {"n_seeds": 5, "gross": rng3("个股毛收益%"), "mkt": rng3("同期等权指数%"), "excess_net": rng3("超额(扣成本)%"),
                          "same_day": rng3("同日选股多出%"), "same_day_t": rng3("同日选股 t 值"), "acct": rng3("账户累计%"), "acct_dd": rng3("账户回撤%"),
                          "acct_sharpe": rng3("账户夏普"), "bench_acct": rng3("基准账户累计%"), "bench_sharpe": rng3("基准账户夏普"),
                          "acct_minus_bench": rng3("账户减基准%"),
                          "seeds_better": int(sum(1 for x in seeds["detail"] if x["候选"] == cid and x["账户减基准%"] > 0))},
            "curve": [round(float(v), 4) for v in a["curve"]], "bench_curve": [round(float(v), 4) for v in b["curve"]],
        }
        trades = [[x.code, names.get(x.code, ""), x.l1, str(x.day1.date()), str(x.buy_date.date()), str(x.sell_date.date()), int(x.hold_days),
                   round(float((x.ret - COST) * 100), 2), x.tier, int(tk), round(float((x.ret - x.mk - COST) * 100), 2)]
                  for x, tk in zip(g.assign(tier=np.where(g["q97.5"], "2.5", np.where(g["q95"], "5", "10"))).itertuples(), taken)]
        trades.sort(key=lambda t: (t[4], t[0]), reverse=True)
        (out_dir / f"bottom_trades_{cid}.json").write_text(json.dumps(trades, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print(f"{cid}: 选中 {len(g)} 笔,成交 {int(taken.sum())} 笔;账户 累计 {sa['cum']}% 回撤 {sa['dd']}% 夏普 {sa['sharpe']};"
              f"基准账户 累计 {sb['cum']}% 回撤 {sb['dd']}% 夏普 {sb['sharpe']}")
    con.close()

    out = {"updated_at": datetime.now().isoformat(timespec="seconds"), "period": [dates[0], dates[-1]], "kind": "research",
           "events": int(n_ev), "tested_trades": int(len(T)), "stake_pct": STAKE * 100, "cost_pct": round(COST * 100, 2),
           "dates": dates, "hs300": [round(float(v), 4) for v in hs_n], "hs300_cum": round(float(hs_n.iloc[-1] - 1) * 100, 1),
           "ew": [round(float(v), 4) for v in ew], "ew_stats": summarize(ew), "order": list(cands), "candidates": cands}
    (out_dir / "bottom.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("已写入", out_dir / "bottom.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
