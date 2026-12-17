"""底部放量模型 v1:按审查意见重新评估。(只用测算期;检验年份 2019 至 2022)

2026-11-17 的审查指出:以前只报绝对收益,没有和"同一段时间市场本身涨了多少"比。这个脚本补上,规格不动。
基准用主板等权指数:主板纳入范围内的股票每天平均涨跌幅累乘。它和这个模型买的票(主板中小盘)最接近。
(每天重新等权的指数会略微偏高,对模型不利的方向。)

对四个候选、5 个随机种子,各算:
  一、超额    每笔交易的毛收益,减去同一持有区间(买入日前一天收盘到卖出日收盘)主板等权指数的涨幅
  二、选股    同一天触发买入的所有信号里,模型选中的比当天全部的平均好多少(控制了"选的是哪一天")
  三、择日    模型选中的那些买入日之后,市场涨得是不是比平常多;把挨在一起的买入日并成"一段行情"再数有几段
  四、账户    逐日盯市、卖出的钱次日才能用(pipeline/bottom_account.py)。
              同时跑一个"基准账户":同样的日子、同样的金额,买的是等权指数(不扣成本)。两者之差才是模型的贡献。

输出: docs/research/bottom_eval.json
用法: python -m research.bottom_eval
"""
from __future__ import annotations

import json
import sys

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
SEEDS = (0, 1, 2, 3, 4)
STAKE = 0.02
HOLD = {"B20": 20, "B10": 10}
MKT = "__mkt__"


def tstat(x: pd.Series) -> float:
    return float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else float("nan")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_colwidth", 40)
    r, cal, _ = build_trades()
    T = r[r["exit"].str.startswith("C")].reset_index(drop=True)
    P = r20.load_paths(T)
    keep = P["ok"]
    T = T[keep].reset_index(drop=True)
    P = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in P.items()}
    S = r20.Sim(P)
    T["c0"] = P["c"][:, 0]                     # 买入日收盘价 ÷ 买入价
    for f in r20.STOCK_FEATS:
        T[f"{f}__rk"] = T.groupby("buy_date")[f].rank(pct=True)
    cal19 = [d for d in cal if d.year >= 2019]

    con = connect()
    m = con.execute("select date, mkt_ret from market where date >= date '2018-12-01' order by date").df()
    m["date"] = pd.to_datetime(m["date"])
    idx = pd.Series((1 + m["mkt_ret"].fillna(0)).cumprod().to_numpy(), index=m["date"])
    prev_day = dict(zip(m["date"].iloc[1:], m["date"].iloc[:-1]))
    idx19 = idx.reindex(cal19)
    bench_hold = summarize(idx19 / idx.reindex([prev_day[cal19[0]]]).iloc[0])
    print(f"一直满仓持有主板等权指数(不扣成本):累计 {bench_hold['cum']}%,年化 {bench_hold['ann']}%,最大回撤 {bench_hold['dd']}%,夏普 {bench_hold['sharpe']}")

    detail, summary = [], {}
    for cname, key in CANDS.items():
        cid = cname.split()[0]
        ret, day = S.run(*key)
        d = T.assign(ret=ret, sell_date=P["dates"][S.rows, day].astype("datetime64[ns]"))
        for seed in SEEDS:
            ps = PARAMS | {"random_state": seed}
            w = walk(d, r20.STOCK_FEATS, ps)
            w = w.merge(d[["code", "buy_date"]].assign(rk=rank_walk(d, ps)), on=["code", "buy_date"], how="left")
            w = w[w["sell_date"].isin(cal19) & w["buy_date"].isin(cal19)].copy()
            w["b0"] = w["buy_date"].map(prev_day)
            w["mk"] = idx.reindex(w["sell_date"]).to_numpy() / idx.reindex(w["b0"]).to_numpy() - 1
            w["ex"] = w["ret"] - w["mk"]
            g = w[w["q90"]].sort_values(["buy_date", "rk"], ascending=[True, False]).reset_index(drop=True)

            # 一、超额
            by_day = g.groupby("buy_date")["ex"].mean()
            yr_ex = {str(int(y)): round(float(v) * 100, 2) for y, v in g.groupby("year")["ex"].mean().items()}
            # 二、同一天内的选股
            day_all = w.groupby("buy_date")["ret"].mean()
            pick = g.groupby("buy_date")["ret"].agg(["mean", "size"])
            diff = pick["mean"] - day_all.reindex(pick.index)
            sel_alpha = float((diff * pick["size"]).sum() / pick["size"].sum())
            # 三、择日(只对固定持有天数的两个候选)
            timing = {}
            if cid in HOLD:
                h = HOLD[cid]
                fwd = (idx.shift(-h) / idx.shift(1) - 1).reindex(cal19).dropna()      # 任意一天:前一天收盘到 h 天后收盘
                on = fwd.reindex(pick.index).dropna()
                days = sorted(pick.index)
                pos = {dd: i for i, dd in enumerate(cal19)}
                ep, last = [], None
                for dd in days:                                                       # 相隔不超过 h 个交易日的买入日并成一段
                    if last is None or pos[dd] - pos[last] > h:
                        ep.append([])
                    ep[-1].append(dd)
                    last = dd
                ep_ret = pd.Series([fwd.reindex(e).mean() for e in ep]).dropna()
                timing = {"买入日数": len(days), "买入日后市场涨幅%": round(float(on.mean()) * 100, 2), "平常任意一天之后%": round(float(fwd.mean()) * 100, 2),
                          "多出%": round(float(on.mean() - fwd.mean()) * 100, 2), "行情段数": len(ep), "按段平均后多出%": round(float(ep_ret.mean() - fwd.mean()) * 100, 2),
                          "按段的 t 值": round(tstat(ep_ret - fwd.mean()), 1)}
            # 四、账户
            codes = sorted(g["code"].unique())
            px = con.execute("""select date, code, close * coalesce(hfq_factor, 1) as ac from bars
                                where date >= date '2018-12-20' and code in (select unnest(?))""", [codes]).df()
            px["date"] = pd.to_datetime(px["date"])
            marks = px.pivot(index="date", columns="code", values="ac").reindex(cal19).ffill()
            marks[MKT] = idx19.to_numpy()
            buy_close = marks.to_numpy()[[cal19.index(b) for b in g["buy_date"]], marks.columns.get_indexer(g["code"])]
            tm = g.assign(mark_id=g["code"], mark_base=buy_close / g["c0"].to_numpy())
            a = run_account(tm, cal19, marks, STAKE, COST)
            tb = g.assign(ret=g["mk"], mark_id=MKT, mark_base=idx.reindex(g["b0"]).to_numpy())
            b = run_account(tb, cal19, marks, STAKE, 0.0)
            sa, sb = summarize(a["curve"]), summarize(b["curve"])
            rel = a["curve"] / b["curve"]
            detail.append({"候选": cid, "种子": seed, "笔数": len(g), "个股毛收益%": round(float(g["ret"].mean()) * 100, 2),
                           "同期等权指数%": round(float(g["mk"].mean()) * 100, 2), "超额(毛)%": round(float(g["ex"].mean()) * 100, 2),
                           "超额(扣成本)%": round(float(g["ex"].mean() - COST) * 100, 2), "按买入日平均的超额%": round(float(by_day.mean()) * 100, 2),
                           "按买入日的 t 值": round(tstat(by_day), 1), "超额为正的年数": sum(v > 0 for v in yr_ex.values()), **{f"超额{y}": v for y, v in yr_ex.items()},
                           "同日选股多出%": round(sel_alpha * 100, 2), "同日选股 t 值": round(tstat(diff), 1), **{f"择日:{k}": v for k, v in timing.items()},
                           "账户累计%": sa["cum"], "账户年化%": sa["ann"], "账户回撤%": sa["dd"], "账户波动%": sa["vol"], "账户夏普": sa["sharpe"],
                           "平均仓位%": round(float(a["expo"].mean()) * 100, 0), "年换手(倍)": round(a["turnover"] / 4, 1),
                           **{f"账户{y}": v for y, v in sa["years"].items()},
                           "基准账户累计%": sb["cum"], "基准账户回撤%": sb["dd"], "基准账户夏普": sb["sharpe"], **{f"基准{y}": v for y, v in sb["years"].items()},
                           "账户减基准%": round(sa["cum"] - sb["cum"], 1), "相对净值最大回撤%": round(float((rel / rel.cummax() - 1).min()) * 100, 1)})
            print(f"  完成 {cid} 种子 {seed}", flush=True)
    con.close()
    D = pd.DataFrame(detail)

    def med(col, cid):
        x = D[D["候选"] == cid][col].dropna()
        return f"{x.median():.2f}({x.min():.2f} 到 {x.max():.2f})" if len(x) else "—"

    print("\n\n一、每笔交易相对主板等权指数(5 个种子:中位数(范围);单位 %):")
    print(pd.DataFrame([{"候选": c, "个股毛收益": med("个股毛收益%", c), "同期等权指数": med("同期等权指数%", c), "超额(毛)": med("超额(毛)%", c),
                         "超额(扣成本)": med("超额(扣成本)%", c), "按买入日的 t 值": med("按买入日的 t 值", c),
                         "超额为正的年数": med("超额为正的年数", c)} for c in D["候选"].unique()]).to_string(index=False))
    print("\n逐年超额(毛,5 个种子的中位数,%):")
    print(D.groupby("候选", sort=False)[[c for c in D.columns if c.startswith("超额20")]].median().round(2).to_string())
    print("\n二、同一天内的选股(模型选中的 减 当天全部触发信号的平均;%):")
    print(pd.DataFrame([{"候选": c, "多出": med("同日选股多出%", c), "t 值": med("同日选股 t 值", c)} for c in D["候选"].unique()]).to_string(index=False))
    print("\n三、择日(买入日之后市场涨了多少;%):")
    tc = [c for c in D.columns if c.startswith("择日:")]
    print(D[D["候选"].isin(HOLD)].groupby("候选", sort=False)[tc].median().round(2).to_string())
    print("\n四、账户(逐日盯市、卖出的钱次日可用;5 个种子:中位数(范围)):")
    print(pd.DataFrame([{"候选": c, "累计%": med("账户累计%", c), "回撤%": med("账户回撤%", c), "夏普": med("账户夏普", c), "平均仓位%": med("平均仓位%", c),
                         "基准账户累计%": med("基准账户累计%", c), "基准回撤%": med("基准账户回撤%", c), "基准夏普": med("基准账户夏普", c),
                         "账户减基准%": med("账户减基准%", c), "账户好于基准的种子数": int((D[D['候选'] == c]["账户减基准%"] > 0).sum())}
                        for c in D["候选"].unique()]).to_string(index=False))
    print("\n账户逐年(5 个种子的中位数,%):")
    print(D.groupby("候选", sort=False)[[c for c in D.columns if c.startswith(("账户20", "基准20"))]].median().round(1).to_string())

    for c in D["候选"].unique():
        x = D[D["候选"] == c]
        summary[c] = {col: {"med": round(float(x[col].median()), 2), "min": round(float(x[col].min()), 2), "max": round(float(x[col].max()), 2)}
                      for col in x.columns if col not in ("候选", "种子") and pd.api.types.is_numeric_dtype(x[col]) and x[col].notna().any()}
    (C.ROOT / "docs" / "research" / "bottom_eval.json").write_text(json.dumps(
        {"benchmark": "主板等权指数(纳入范围内股票每日平均涨跌幅累乘),不扣成本", "hold_index": bench_hold, "summary": summary, "detail": detail},
        ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
