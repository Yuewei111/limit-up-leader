"""第 2 步第二十四轮:学一个"同一天里谁更好"的打分,只买分数最高的几只,不凑满仓。(只用测算期 2016 至 2022 年)

第二十三轮发现:原来的模型分得清哪些天的信号好,分不清同一天里谁更好。
这一轮专门训练一个"日内排序模型":
  目标    每笔交易的收益减去当天所有同类信号的平均收益(只学"比同一天的别人好多少")
  指标    27 个个股和板块指标,再加上每个指标在当天所有信号里的排名(0 到 1),共 54 个
  样本    当天至少有 5 个信号的日子
  参数    和原模型相同,事先定死;逐年滚动 2019 至 2022
用法:原模型决定"这笔值不值得做"(过前 10% 门槛),日内排序模型决定"今天这些里先买谁"。

检验三件事:
  一、日内排序模型到底有没有区分力:在候选超过 5 只的日子里,它排前 5 的,比当天其余的好多少
  二、放进账户:按它的分数从高到低买,和随机抽 200 次比
  三、不凑满仓:门槛收严(前 10% / 5% / 2.5%)、每天最多买 1 / 2 / 3 只,看账户和平均持仓只数

输出: docs/research/round24_within_day_ranker.json
用法: python -m research.round24_within_day_ranker
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from pipeline import config as C
from research import round20_exit_study as r20
from research.round12_two_board_confirm import COST
from research.round18_bottom_model import PARAMS, TEST_YEARS, build_trades
from research.round19_bottom_model_robust import walk
from research.round23_account_selection import CANDS, account

r20.K = 61
RANK_FEATS = [f"{f}__rk" for f in r20.STOCK_FEATS]


def rank_walk(d: pd.DataFrame, params: dict = PARAMS) -> pd.Series:
    """逐年滚动训练日内排序模型,返回测试期每笔交易的日内分数。"""
    n_day = d.groupby("buy_date")["ret"].transform("size")
    y_rel = (d["ret"].clip(-0.15, 0.30) - d.groupby("buy_date")["ret"].transform(lambda s: s.clip(-0.15, 0.30).mean()))
    X = d[r20.STOCK_FEATS + RANK_FEATS].astype(float)
    score = pd.Series(np.nan, index=d.index)
    for yr in TEST_YEARS:
        tr = ((d["sell_date"] < pd.Timestamp(f"{yr}-01-01")) & (n_day >= 5)).to_numpy()
        te = (d["year"] == yr).to_numpy()
        mdl = HistGradientBoostingRegressor(**params).fit(X[tr], y_rel[tr])
        score[te] = mdl.predict(X[te])
    return score


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_colwidth", 34)
    r, cal, _ = build_trades()
    T = r[r["exit"].str.startswith("C")].reset_index(drop=True)
    P = r20.load_paths(T)
    keep = P["ok"]
    T = T[keep].reset_index(drop=True)
    P = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in P.items()}
    S = r20.Sim(P)
    for f in r20.STOCK_FEATS:  # 每个指标在当天所有信号里的排名
        T[f"{f}__rk"] = T.groupby("buy_date")[f].rank(pct=True)
    cal19 = [d for d in cal if d.year >= 2019]
    cal_idx = {d: i for i, d in enumerate(cal19)}
    years = np.array([d.year for d in cal19])
    rng = np.random.default_rng(0)
    out = {}

    def yearly(curve):
        res, prev = {}, 1.0
        for y in TEST_YEARS:
            last = curve[years == y][-1]
            res[str(y)] = round((last / prev - 1) * 100, 1)
            prev = last
        return res

    for cname, key in CANDS.items():
        ret, day = S.run(*key)
        d = T.assign(ret=ret, sell_date=P["dates"][S.rows, day].astype("datetime64[ns]"))
        w = walk(d, r20.STOCK_FEATS, PARAMS)
        d["rk_score"] = rank_walk(d)
        w = w.merge(d[["code", "buy_date", "rk_score"]], on=["code", "buy_date"], how="left")
        ok = w["sell_date"].isin(cal_idx) & w["buy_date"].isin(cal_idx)
        g = w[w["q90"] & ok].copy()
        print(f"\n\n================ {cname} ================")

        # ---------- 一、日内排序模型有没有区分力 ----------
        def day_ic(frame, col):
            v = [x[col].corr(x["ret"], method="spearman") for _, x in frame.groupby("buy_date") if len(x) >= 10]
            return round(float(np.nanmean(v)), 3), len(v)
        allt = w[ok]
        ic_new, nd = day_ic(allt, "rk_score")
        ic_old, _ = day_ic(allt, "pred")
        big = g.groupby("buy_date").filter(lambda x: len(x) > 5)
        big = big.assign(r_new=big.groupby("buy_date")["rk_score"].rank(ascending=False, method="first"),
                         r_old=big.groupby("buy_date")["pred"].rank(ascending=False, method="first"))
        net = lambda x: round((x["ret"].mean() - COST) * 100, 2) if len(x) else None  # noqa: E731
        day_mean = lambda x: round((x.groupby("buy_date")["ret"].mean().mean() - COST) * 100, 2) if len(x) else None  # noqa: E731
        one = {"全部信号的日内排序相关(≥10 只的日子)": {"日内排序模型": ic_new, "原模型": ic_old, "天数": nd},
               "候选超过 5 只的日子": int(big["buy_date"].nunique()),
               "按天平均:日内模型前 5": day_mean(big[big["r_new"] <= 5]), "按天平均:原模型前 5": day_mean(big[big["r_old"] <= 5]),
               "按天平均:当天全部候选": day_mean(big), "按天平均:日内模型排 5 名以后": day_mean(big[big["r_new"] > 5])}
        ys = {}
        for y, bb in big.groupby("year"):
            ys[int(y)] = {"日内模型前 5": day_mean(bb[bb["r_new"] <= 5]), "当天全部": day_mean(bb), "天数": int(bb["buy_date"].nunique())}
        one["逐年"] = ys
        print("一、区分力:")
        for k, v in one.items():
            print(f"   {k}: {v}")

        # ---------- 二、放进账户 ----------
        two = {}
        for cfg, (pct, slots) in {"每只 20%、最多 5 只": (0.20, 5), "每只 10%、最多 10 只": (0.10, 10)}.items():
            rc = np.array([account(g.assign(_r=rng.random(len(g))).sort_values(["buy_date", "_r"]), cal_idx, len(cal19), pct, slots)["cum"]
                           for _ in range(200)])
            rows = [{"买入顺序": "随机(200 次中位数)", "累计%": round(float(np.median(rc)), 1), "去掉 2% 后的范围": f"{np.percentile(rc, 10):.0f} 到 {np.percentile(rc, 90):.0f}"}]
            p90 = float(np.percentile(rc, 90))
            for name, col, cap in (("原模型预测值", "pred", None), ("日内排序模型", "rk_score", None), ("日内排序模型 + 每板块 2 只", "rk_score", 2)):
                gg = g.sort_values(["buy_date", col], ascending=[True, False])
                a = account(gg, cal_idx, len(cal19), pct, slots, cap)
                pert = [account(gg[rng.random(len(gg)) >= 0.02], cal_idx, len(cal19), pct, slots, cap)["cum"] for _ in range(30)]
                yr = yearly(a["curve"])
                rows.append({"买入顺序": name, "累计%": round(a["cum"], 1), "回撤%": round(a["dd"], 1), "成交笔数": a["n"],
                             "成交的每笔净收益%": round(a["avg"], 2), "去掉 2% 后的范围": f"{np.percentile(pert, 10):.0f} 到 {np.percentile(pert, 90):.0f}",
                             **yr, "赚钱年数": sum(v > 0 for v in yr.values()), "高于随机九成": "是" if a["cum"] > p90 else "否"})
            print(f"\n二、账户,{cfg}:")
            print(pd.DataFrame(rows).to_string(index=False))
            two[cfg] = rows

        # ---------- 三、不凑满仓 ----------
        rows = []
        for q in (90, 95, 97.5):
            for per_day in (1, 2, 3, 99):
                gq = w[w[f"q{q}"] & ok].copy()
                gq["r"] = gq.groupby("buy_date")["rk_score"].rank(ascending=False, method="first")
                gq = gq[gq["r"] <= per_day].sort_values(["buy_date", "r"])
                if len(gq) < 30:
                    continue
                a = account(gq, cal_idx, len(cal19), 0.20, 5)
                yr = yearly(a["curve"])
                rows.append({"门槛": f"训练期前 {100 - q}%", "每天最多买": "不限" if per_day == 99 else f"{per_day} 只", "可选笔数": len(gq),
                             "可选的每笔净收益%": net(gq), "成交笔数": a["n"], "成交的每笔净收益%": round(a["avg"], 2), "平均持仓只数": round(a["held"], 2),
                             "累计%": round(a["cum"], 1), "回撤%": round(a["dd"], 1), **yr, "赚钱年数": sum(v > 0 for v in yr.values())})
        print("\n三、不凑满仓(每只 20%、最多 5 只;当天按日内排序模型的分数挑):")
        print(pd.DataFrame(rows).to_string(index=False))
        out[cname] = {"skill": one, "accounts": two, "not_full": rows}

    (C.ROOT / "docs" / "research" / "round24_within_day_ranker.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
