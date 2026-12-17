"""第 2 步第二十七轮:平铺(每只小仓位、只数不限)用 5 个随机种子验证。(只用测算期;检验年份 2019 至 2022)

第二十六轮在规格种子上看到:仓位摊薄后回撤大幅变小、2022 年转正。之前"分档下注"就是单次结果夸大了效果,所以这次先验证。
四个候选 × 5 个种子,每个都重新训练原模型和日内排序模型,然后比较这些仓位规则:
  分档下注(定稿规格,每板块最多 2 只) / 每只 5% / 每只 2% / 每只 1%(后三种只数不限、不限板块,按日内排序模型的分数买)
事先定的判定标准(每只 2% 对比分档下注,20 种"候选 × 种子"里):
  1. 回撤更小的不少于 16 种
  2. 累计收益的中位数,四个候选里至少三个不低于分档下注的 0.8 倍(允许少赚一点换稳定)
  3. 5 个种子之间累计收益的极差(最大减最小),四个候选里至少三个比分档下注小
三条都满足,才建议把仓位改成平铺。

输出: docs/research/round27_spread_seeds.json
用法: python -m research.round27_spread_seeds
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from pipeline import config as C
from research import round20_exit_study as r20
from research import round25_position_sizing as r25
from research.round18_bottom_model import PARAMS, build_trades
from research.round19_bottom_model_robust import walk
from research.round23_account_selection import CANDS
from research.round24_within_day_ranker import rank_walk

r20.K = 61
SEEDS = (0, 1, 2, 3, 4)
RULES = ["分档下注", "每只 5%", "每只 2%", "每只 1%"]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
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

    def run(g, rule):
        if rule == "分档下注":
            r25.MIN_STAKE = 0.03
            a = r25.account(g.assign(stake=np.where(g["q97.5"], 0.30, np.where(g["q95"], 0.20, 0.10))), cal_idx, len(cal19), 99, 2)
        else:
            r25.MIN_STAKE = 0.001
            a = r25.account(g.assign(stake=float(rule.split()[1].rstrip("%")) / 100), cal_idx, len(cal19), 99, 99)
        y22 = (a["curve"][years == 2022][-1] / a["curve"][years == 2021][-1] - 1) * 100
        yrs, prev = [], 1.0
        for y in (2019, 2020, 2021, 2022):
            last = a["curve"][years == y][-1]
            yrs.append(last / prev - 1)
            prev = last
        return {"cum": a["cum"], "dd": a["dd"], "y22": y22, "expo": a["expo"], "n": a["n"], "pos_years": sum(v > 0 for v in yrs)}

    out, detail = {}, []
    for cname, key in CANDS.items():
        cid = cname.split()[0]
        ret, day = S.run(*key)
        d = T.assign(ret=ret, sell_date=P["dates"][S.rows, day].astype("datetime64[ns]"))
        for seed in SEEDS:
            ps = PARAMS | {"random_state": seed}
            w = walk(d, r20.STOCK_FEATS, ps)
            w = w.merge(d[["code", "buy_date"]].assign(rk=rank_walk(d, ps)), on=["code", "buy_date"], how="left")
            w = w[w["sell_date"].isin(cal_idx) & w["buy_date"].isin(cal_idx)]
            g = w[w["q90"]].sort_values(["buy_date", "rk"], ascending=[True, False])
            for rule in RULES:
                detail.append({"候选": cid, "种子": seed, "规则": rule, **run(g, rule)})
            print(f"  完成 {cid} 种子 {seed}", flush=True)
    r25.MIN_STAKE = 0.03
    D = pd.DataFrame(detail)

    rows = []
    for (cid, rule), x in D.groupby(["候选", "规则"], sort=False):
        rows.append({"候选": cid, "规则": rule, "累计中位数%": round(x["cum"].median(), 1), "累计最小%": round(x["cum"].min(), 1), "累计最大%": round(x["cum"].max(), 1),
                     "极差": round(x["cum"].max() - x["cum"].min(), 1), "回撤中位数%": round(x["dd"].median(), 1), "回撤最差%": round(x["dd"].min(), 1),
                     "2022 中位数%": round(x["y22"].median(), 1), "2022 为正的种子数": int((x["y22"] > 0).sum()),
                     "赚钱年数中位数": float(x["pos_years"].median()), "平均仓位%": round(x["expo"].mean(), 0), "成交笔数": int(x["n"].median())})
    t = pd.DataFrame(rows)
    print("\n四个候选 × 四种仓位规则,5 个种子:")
    print(t.to_string(index=False))

    # 判定:每只 2% 对比分档下注
    piv = D.pivot_table(index=["候选", "种子"], columns="规则", values=["cum", "dd"])
    verdict = {}
    for alt in ("每只 5%", "每只 2%", "每只 1%"):
        dd_better = int((piv["dd"][alt] > piv["dd"]["分档下注"]).sum())
        med = t.pivot(index="候选", columns="规则", values="累计中位数%")
        rng = t.pivot(index="候选", columns="规则", values="极差")
        c2 = int((med[alt] >= 0.8 * med["分档下注"]).sum())
        c3 = int((rng[alt] < rng["分档下注"]).sum())
        ok = dd_better >= 16 and c2 >= 3 and c3 >= 3
        verdict[alt] = {"回撤更小的(共 20)": dd_better, "累计中位数不低于 0.8 倍的候选数(共 4)": c2, "极差更小的候选数(共 4)": c3, "三条都满足": ok}
        print(f"\n{alt} 对比分档下注:回撤更小 {dd_better}/20;累计中位数不低于 0.8 倍的候选 {c2}/4;种子间极差更小的候选 {c3}/4 → {'通过' if ok else '不通过'}")

    (C.ROOT / "docs" / "research" / "round27_spread_seeds.json").write_text(
        json.dumps({"summary": rows, "verdict": verdict, "detail": detail}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
