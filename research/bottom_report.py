"""底部放量阳线模型 v1:按定稿规格(含修订一、修订二)在测算期内的检验结果。(只用测算期;检验年份 2019 至 2022)

规格见 models/bottom_spec_v1.json。这个脚本不试任何新东西,只把定稿规格原样跑一遍,把结果整理出来:
  一、选中的交易(不考虑资金):三档门槛各自的笔数、每笔净收益、胜率、逐年
  二、分档下注的账户:累计、年化、回撤、逐年、仓位、噪声范围,和同期沪深 300 对比
逐年滚动:预测某一年,只用那一年之前已经卖出的交易训练。

说明:为了让四种卖法用同一批交易,要求买入后有 60 个交易日的行情,所以 2022 年 10 月以后买入的不在内。

输出: docs/research/bottom_v1_research.json、docs/research/bottom_v1_equity.csv、data/bottom_v1_research_trades.parquet
用法: python -m research.bottom_report
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from pipeline import config as C
from research import round20_exit_study as r20
from research.round12_two_board_confirm import COST
from research.round18_bottom_model import PARAMS, TEST_YEARS, build_trades
from research.round19_bottom_model_robust import walk
from research.round23_account_selection import CANDS
from research.round24_within_day_ranker import rank_walk
from research.round25_position_sizing import account

r20.K = 61
TIERS = {"前 10%": "q90", "前 5%": "q95", "前 2.5%": "q97.5"}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_colwidth", 40)
    r, cal, n_ev = build_trades()
    T = r[r["exit"].str.startswith("C")].reset_index(drop=True)
    P = r20.load_paths(T)
    keep = P["ok"]
    T = T[keep].reset_index(drop=True)
    P = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in P.items()}
    S = r20.Sim(P)
    for f in r20.STOCK_FEATS:
        T[f"{f}__rk"] = T.groupby("buy_date")[f].rank(pct=True)
    cal19 = [d for d in cal if d.year >= 2019]
    cal_idx = {d: i for i, d in enumerate(cal19)}
    years = np.array([d.year for d in cal19])
    rng = np.random.default_rng(0)
    hs = pd.read_csv(C.DATA / "hs300.csv")
    hs["date"] = pd.to_datetime(hs["date"])
    hs = hs[(hs["date"] >= cal19[0]) & (hs["date"] <= cal19[-1])].set_index("date")["close"]  # 只取测算期内的日期
    hs_cum = (hs.iloc[-1] / hs.iloc[0] - 1) * 100
    hs_year = {str(y): round((g.iloc[-1] / (hs[hs.index.year < y].iloc[-1] if (hs.index.year < y).any() else g.iloc[0]) - 1) * 100, 1)
               for y, g in hs.groupby(hs.index.year)}
    print(f"信号 {n_ev} 次;可检验的交易 {len(T)} 笔;检验期 {cal19[0].date()} 至 {cal19[-1].date()};同期沪深 300 {hs_cum:.1f}%,逐年 {hs_year}")

    out = {"period": [str(cal19[0].date()), str(cal19[-1].date())], "hs300_pct": round(float(hs_cum), 1), "hs300_by_year": hs_year, "candidates": {}}
    curves, all_trades, summary = {}, [], []
    for cname, key in CANDS.items():
        cid = cname.split()[0]
        ret, day = S.run(*key)
        d = T.assign(ret=ret, sell_date=P["dates"][S.rows, day].astype("datetime64[ns]"), hold_days=day)
        w = walk(d, r20.STOCK_FEATS, PARAMS)
        d["rk_score"] = rank_walk(d)
        w = w.merge(d[["code", "buy_date", "rk_score"]], on=["code", "buy_date"], how="left")
        w = w[w["sell_date"].isin(cal_idx) & w["buy_date"].isin(cal_idx)].copy()
        print(f"\n\n================ {cname} ================")
        print(f"检验期全部交易 {len(w)} 笔,不筛选每笔净收益 {(w['ret'].mean() - COST) * 100:.2f}%")

        # 一、选中的交易
        rows = []
        for tn, col in TIERS.items():
            g = w[w[col]]
            row = {"门槛": tn, "笔数": len(g), "每笔净收益%": round((g["ret"].mean() - COST) * 100, 2), "中位数%": round((g["ret"].median() - COST) * 100, 2),
                   "胜率%": round((g["ret"] > COST).mean() * 100, 1), "平均持有天数": round(g["hold_days"].mean(), 1),
                   "亏 10% 以上占比%": round((g["ret"] < -0.10).mean() * 100, 1), "赚 20% 以上占比%": round((g["ret"] > 0.20).mean() * 100, 1)}
            ys = {str(y): round((gg["ret"].mean() - COST) * 100, 2) for y, gg in g.groupby("year")}
            row |= ys | {"为正年数": sum(v > 0 for v in ys.values())}
            rows.append(row)
        t1 = pd.DataFrame(rows)
        print("一、选中的交易(不考虑资金够不够):")
        print(t1.to_string(index=False))

        # 二、分档下注的账户
        g = w[w["q90"]].sort_values(["buy_date", "rk_score"], ascending=[True, False]).copy()
        g["stake"] = np.where(g["q97.5"], 0.30, np.where(g["q95"], 0.20, 0.10))
        a = account(g, cal_idx, len(cal19))
        pert = [account(g[rng.random(len(g)) >= 0.02], cal_idx, len(cal19))["cum"] for _ in range(100)]
        curve = pd.Series(a["curve"], index=cal19)
        yr, prev = {}, 1.0
        for y in TEST_YEARS:
            last = a["curve"][years == y][-1]
            yr[str(y)] = round((last / prev - 1) * 100, 1)
            prev = last
        n_years = (cal19[-1] - cal19[0]).days / 365.25
        mon = curve.resample("ME").last().pct_change().dropna()
        peak = curve.cummax()
        under = (curve < peak).astype(int)
        longest = int(under.groupby((under == 0).cumsum()).sum().max())
        acct = {"累计%": round(a["cum"], 1), "年化%": round(((1 + a["cum"] / 100) ** (1 / n_years) - 1) * 100, 1), "最大回撤%": round(a["dd"], 1),
                "成交笔数": a["n"], "按金额加权的每笔净收益%": round(a["wavg"], 2), "平均仓位%": round(a["expo"], 0),
                "赚钱月份占比%": round(float((mon > 0).mean() * 100), 0), "最长没创新高的交易日数": longest, **yr,
                "赚钱年数": sum(v > 0 for v in yr.values()),
                "去掉 2% 交易重跑 100 次:累计的一成到九成": f"{np.percentile(pert, 10):.0f} 到 {np.percentile(pert, 90):.0f}"}
        print("\n二、分档下注的账户(前 2.5% 下 30%、前 5% 下 20%、前 10% 下 10%;按日内排序模型买;每板块最多 2 只):")
        for k, v in acct.items():
            print(f"   {k}: {v}")
        curves[cid] = curve
        g["candidate"] = cid
        all_trades.append(g[["candidate", "code", "day1", "buy_date", "sell_date", "ret", "hold_days", "pred", "rk_score", "stake", "l1", "year"]])

        # 三、换随机种子(规格里定的是 0;另跑 4 个只为了看结果有多稳)
        srows = [{"种子": "0(规格)", "前10%笔数": int(t1.iloc[0]["笔数"]), "前10%每笔%": t1.iloc[0]["每笔净收益%"], "前5%每笔%": t1.iloc[1]["每笔净收益%"],
                  "账户累计%": acct["累计%"], "回撤%": acct["最大回撤%"], **yr}]
        flat = account(g.assign(stake=0.20), cal_idx, len(cal19), 5)  # 对照:修订二之前的仓位(每只 20%,最多 5 只)
        srows[0] |= {"对照(每只20%最多5只):累计%": round(flat["cum"], 1), "对照:回撤%": round(flat["dd"], 1)}
        for seed in (1, 2, 3, 4):
            ps = PARAMS | {"random_state": seed}
            ws = walk(d, r20.STOCK_FEATS, ps)
            ws = ws.merge(d[["code", "buy_date"]].assign(rk_s=rank_walk(d, ps)), on=["code", "buy_date"], how="left")
            ws = ws[ws["sell_date"].isin(cal_idx) & ws["buy_date"].isin(cal_idx)]
            gs = ws[ws["q90"]].sort_values(["buy_date", "rk_s"], ascending=[True, False]).copy()
            gs["stake"] = np.where(gs["q97.5"], 0.30, np.where(gs["q95"], 0.20, 0.10))
            as_ = account(gs, cal_idx, len(cal19))
            ys, pv = {}, 1.0
            for y in TEST_YEARS:
                last = as_["curve"][years == y][-1]
                ys[str(y)] = round((last / pv - 1) * 100, 1)
                pv = last
            srows.append({"种子": str(seed), "前10%笔数": len(gs), "前10%每笔%": round((gs["ret"].mean() - COST) * 100, 2),
                          "前5%每笔%": round((ws[ws["q95"]]["ret"].mean() - COST) * 100, 2),
                          "账户累计%": round(as_["cum"], 1), "回撤%": round(as_["dd"], 1), **ys})
            fl = account(gs.assign(stake=0.20), cal_idx, len(cal19), 5)
            srows[-1] |= {"对照(每只20%最多5只):累计%": round(fl["cum"], 1), "对照:回撤%": round(fl["dd"], 1)}
        st = pd.DataFrame(srows)
        print("\n三、换随机种子:")
        print(st.to_string(index=False))
        print(f"   5 个种子:前 10% 每笔 {st['前10%每笔%'].min()} 到 {st['前10%每笔%'].max()};账户累计 {st['账户累计%'].min()} 到 {st['账户累计%'].max()}(中位数 {st['账户累计%'].median()});"
              f"回撤 {st['回撤%'].min()} 到 {st['回撤%'].max()};2022 年 {st['2022'].min()} 到 {st['2022'].max()}")
        better = int((st["账户累计%"] > st["对照(每只20%最多5只):累计%"]).sum())
        lower_dd = int((st["回撤%"] > st["对照:回撤%"]).sum())
        print(f"   分档下注对比每只 20%:5 个种子里累计更高的 {better} 个,回撤更小的 {lower_dd} 个;"
              f"对照的累计中位数 {st['对照(每只20%最多5只):累计%'].median()},回撤中位数 {st['对照:回撤%'].median()}(分档下注回撤中位数 {st['回撤%'].median()})")
        seeds_out = srows
        out["candidates"][cname] = {"all_trades": int(len(w)), "all_net_pct": round(float((w["ret"].mean() - COST) * 100), 2),
                                    "selected": rows, "account": acct, "seeds": seeds_out}
        summary.append({"候选": cname, "前10%每笔%": t1.iloc[0]["每笔净收益%"], "胜率%": t1.iloc[0]["胜率%"], "为正年数": t1.iloc[0]["为正年数"],
                        "账户累计%": acct["累计%"], "年化%": acct["年化%"], "回撤%": acct["最大回撤%"], **yr, "噪声范围": acct["去掉 2% 交易重跑 100 次:累计的一成到九成"]})

    print("\n\n================ 汇总 ================")
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"同期沪深 300:{hs_cum:.1f}%,逐年 {hs_year}")
    eq = pd.DataFrame(curves)
    eq["hs300"] = (hs / hs.iloc[0]).reindex(eq.index).ffill()
    eq.index.name = "date"
    eq.round(5).to_csv(C.ROOT / "docs" / "research" / "bottom_v1_equity.csv")
    pd.concat(all_trades).to_parquet(C.DATA / "bottom_v1_research_trades.parquet", index=False)
    (C.ROOT / "docs" / "research" / "bottom_v1_research.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
