"""第 2 步第二十五轮:行情好就多买、行情不好就少买或不买。(只用测算期 2016 至 2022 年)

用户的意思:不是限制每天买几只,而是仓位跟着行情走。行情好满仓,行情不好轻仓或空仓。

怎么判断"行情好":用前一天全市场出了多少个同类信号(涨 5% 以上的放量阳线、前一天没涨停)。
这个数在买入前一天收盘就知道,不偷看。第十八轮里它是模型最看重的指标:信号多的日子,第二天买进去的平均更赚。
分档的界线只用 2016 至 2018 年的数据定:信号数排在那三年前 30% 的算"强日",后 30% 的算"弱日",中间算"平日"。

在已修订的规格(过前 10% 门槛、按日内排序模型的分数买、每板块最多 2 只)上,只改每笔下多少钱:
  基准  每只 20%,最多 5 只
  W1    强日每只 20%,平日 15%,弱日 10%                        (轻重有别)
  W2    强日每只 20%,平日 10%,弱日不买                        (弱日空仓)
  W3    强日每只 25%(最多 4 只就满),平日 10%,弱日不买        (强日更集中)
  W4    强日每只 10%(可以买到 10 只),平日 10%,弱日不买       (强日更分散)
  W5    按个股分数分档:过前 2.5% 门槛的 30%,前 5% 的 20%,前 10% 的 10%
  W6    W2 + W5:弱日只买过前 5% 门槛的;强日和平日按 W5 分档
都以现金用完为止,不借钱。

先检验前提:强日、平日、弱日买进去的每笔收益,是不是真的有高低。再看账户。

输出: docs/research/round25_position_sizing.json
用法: python -m research.round25_position_sizing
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
from research.round24_within_day_ranker import RANK_FEATS, rank_walk  # noqa: F401

r20.K = 61
MIN_STAKE = 0.03  # 剩下的钱不到总资产 3% 就不买了


def account(tr: pd.DataFrame, cal_idx: dict, n_days: int, max_pos: int = 99, cap: int = 2) -> dict:
    """tr 已按买入先后排好,带 stake 列(这笔想用总资产的几成;0 表示不买)。"""
    buy_i, sell_i = tr["buy_date"].map(cal_idx).to_numpy(), tr["sell_date"].map(cal_idx).to_numpy()
    ret, code, sec, want = tr["ret"].to_numpy(), tr["code"].to_numpy(), tr["l1"].to_numpy(), tr["stake"].to_numpy()
    by_day: dict[int, list[int]] = {}
    for j, b in enumerate(buy_i):
        by_day.setdefault(int(b), []).append(j)
    cash, pos, curve, expo, rets, w = 1.0, [], np.empty(n_days), np.empty(n_days), [], []
    for d in range(n_days):
        for p in [p for p in pos if p[0] == d]:
            cash += p[1] * (1 + p[2] - COST)
            pos.remove(p)
        eq = cash + sum(p[1] for p in pos)
        for j in by_day.get(d, ()):
            if want[j] <= 0 or len(pos) >= max_pos:
                continue
            if any(p[3] == code[j] for p in pos) or sum(p[4] == sec[j] for p in pos) >= cap:
                continue
            stake = min(want[j] * eq, cash)
            if stake < MIN_STAKE * eq:
                continue
            cash -= stake
            pos.append((int(sell_i[j]), stake, ret[j], code[j], sec[j]))
            rets.append(ret[j])
            w.append(stake)
        tot = cash + sum(p[1] for p in pos)
        curve[d], expo[d] = tot, 1 - cash / tot
    w = np.array(w)
    return {"cum": (curve[-1] - 1) * 100, "dd": float((curve / np.maximum.accumulate(curve) - 1).min() * 100), "n": len(rets),
            "avg": (np.mean(rets) - COST) * 100 if rets else np.nan,
            "wavg": (np.average(rets, weights=w) - COST) * 100 if rets else np.nan, "expo": float(expo.mean() * 100), "curve": curve}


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
    for f in r20.STOCK_FEATS:
        T[f"{f}__rk"] = T.groupby("buy_date")[f].rank(pct=True)
    cal19 = [d for d in cal if d.year >= 2019]
    cal_idx = {d: i for i, d in enumerate(cal19)}
    years = np.array([d.year for d in cal19])
    rng = np.random.default_rng(0)

    # 强弱日的界线:只用 2016 至 2018 年每个信号日的信号数来定
    per_day = T[T["year"] < 2019].groupby("day1")["mkt_events"].first()
    lo, hi = float(per_day.quantile(0.3)), float(per_day.quantile(0.7))
    print(f"界线(2016 至 2018 年定):前一天全市场同类信号 ≥ {hi:.0f} 个算强日,≤ {lo:.0f} 个算弱日")

    def yearly(curve):
        res, prev = {}, 1.0
        for y in TEST_YEARS:
            last = curve[years == y][-1]
            res[str(y)] = round((last / prev - 1) * 100, 1)
            prev = last
        return res

    out = {"cut": {"weak_le": lo, "strong_ge": hi}}
    for cname, key in CANDS.items():
        ret, day = S.run(*key)
        d = T.assign(ret=ret, sell_date=P["dates"][S.rows, day].astype("datetime64[ns]"))
        w = walk(d, r20.STOCK_FEATS, PARAMS)
        d["rk_score"] = rank_walk(d)
        w = w.merge(d[["code", "buy_date", "rk_score"]], on=["code", "buy_date"], how="left")
        ok = w["sell_date"].isin(cal_idx) & w["buy_date"].isin(cal_idx)
        w = w[ok].copy()
        w["regime"] = np.where(w["mkt_events"] >= hi, "强日", np.where(w["mkt_events"] <= lo, "弱日", "平日"))
        g = w[w["q90"]].sort_values(["buy_date", "rk_score"], ascending=[True, False]).copy()
        print(f"\n\n================ {cname} ================")

        # ---------- 一、前提:强日、平日、弱日的每笔收益 ----------
        rows = []
        for reg in ("强日", "平日", "弱日"):
            a, b = w[w["regime"] == reg], g[g["regime"] == reg]
            row = {"行情": reg, "买入日天数": int(a["buy_date"].nunique()), "全部信号:笔数": len(a), "全部信号:净收益%": round((a["ret"].mean() - COST) * 100, 2),
                   "过门槛:笔数": len(b), "过门槛:净收益%": round((b["ret"].mean() - COST) * 100, 2) if len(b) else None,
                   "过门槛:胜率%": round((b["ret"] > COST).mean() * 100, 1) if len(b) else None}
            for y, bb in b.groupby("year"):
                row[str(y)] = round((bb["ret"].mean() - COST) * 100, 2)
            rows.append(row)
        prem = pd.DataFrame(rows)
        print("一、前提检验(每笔净收益):")
        print(prem.to_string(index=False))

        # ---------- 二、各种仓位规则 ----------
        strong, weak = (g["regime"] == "强日").to_numpy(), (g["regime"] == "弱日").to_numpy()
        tier = np.where(g["q97.5"], 0.30, np.where(g["q95"], 0.20, 0.10))
        sizing = {
            "基准:每只 20%,最多 5 只": (np.full(len(g), 0.20), 5),
            "W1 强 20% / 平 15% / 弱 10%": (np.where(strong, 0.20, np.where(weak, 0.10, 0.15)), 99),
            "W2 强 20% / 平 10% / 弱不买": (np.where(strong, 0.20, np.where(weak, 0.0, 0.10)), 99),
            "W3 强 25% / 平 10% / 弱不买": (np.where(strong, 0.25, np.where(weak, 0.0, 0.10)), 99),
            "W4 强 10% / 平 10% / 弱不买": (np.where(strong | ~weak, 0.10, 0.0), 99),
            "W5 按分数:30% / 20% / 10%": (tier, 99),
            "W6 弱日只买前 5% + 按分数分档": (np.where(weak & ~g["q95"].to_numpy(), 0.0, tier), 99),
        }
        rows = []
        for name, (stake, mp) in sizing.items():
            gg = g.assign(stake=stake)
            a = account(gg, cal_idx, len(cal19), mp)
            pert = [account(gg[rng.random(len(gg)) >= 0.02], cal_idx, len(cal19), mp)["cum"] for _ in range(30)]
            yr = yearly(a["curve"])
            rows.append({"仓位规则": name, "累计%": round(a["cum"], 1), "回撤%": round(a["dd"], 1), "累计÷回撤": round(a["cum"] / abs(a["dd"]), 2),
                         "成交笔数": a["n"], "按金额加权的每笔净收益%": round(a["wavg"], 2), "平均仓位%": round(a["expo"], 0),
                         "去掉 2% 后的范围": f"{np.percentile(pert, 10):.0f} 到 {np.percentile(pert, 90):.0f}", **yr,
                         "赚钱年数": sum(v > 0 for v in yr.values())})
        t = pd.DataFrame(rows)
        print("\n二、仓位规则(过前 10% 门槛、按日内排序模型买、每板块最多 2 只):")
        print(t.to_string(index=False))
        out[cname] = {"premise": rows and prem.to_dict("records"), "sizing": rows}

    (C.ROOT / "docs" / "research" / "round25_position_sizing.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
