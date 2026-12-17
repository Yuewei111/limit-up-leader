"""第 2 步:在测算期内比较规则打分版和机器学习版(只用 2016 至 2022 年)。

方法:逐年往前滚动。要检验某一年,就只用这一年之前的数据训练,再看这一年的表现。
  检验 2019 年 ← 用 2016 至 2018 年训练
  检验 2020 年 ← 用 2016 至 2019 年训练
  检验 2021 年 ← 用 2016 至 2020 年训练
  检验 2022 年 ← 用 2016 至 2021 年训练
这样每一年的结果都来自"当时还没见过的数据",和回测期的检验方式一致。

每天的名单:评分最高的 5 只,且评分不低于 80(即超过训练样本里 80% 的涨停股);没有达标的就是空名单。

比较的版本:
  rule      规则打分版
  ml        机器学习版(预测连板)
  ml_ret    机器学习,但预测的是"次日开盘买、再下一日开盘卖"的收益(只是探索:连板和赚钱是两件事)
基准线:
  全部涨停股的平均连板率
  随机选 5 只的连板率(每天的平均连板率再对天数取平均)

输出: docs/research/models.json、docs/research/sim_*.csv
用法: python -m research.models
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from pipeline import config as C
from pipeline import sim, theory
from pipeline.db import connect
from pipeline.score_ml import FEATURES, PARAMS, MLScorer, matrix
from pipeline.score_rule import RuleScorer
from pipeline.sentiment import add_sentiment

TEST_YEARS = [2019, 2020, 2021, 2022]
MIN_SCORE = C.MIN_SCORE
ROUND_TRIP_COST = 2 * C.SLIPPAGE + 2 * C.COMMISSION + C.STAMP_DUTY_OLD  # 一买一卖的总成本,约 0.55%


def load():
    con = connect()
    f = con.execute(f"select * from features where date >= date '{C.RESEARCH_START}' and hit is not null order by date, code").df()
    market = add_sentiment(con.execute("select * from market order by date").df())
    con.close()
    f["date"] = pd.to_datetime(f["date"])
    market["date"] = pd.to_datetime(market["date"])
    f["year"] = f["date"].dt.year
    f["hit"] = f["hit"].astype(int)
    f["buyable"] = ~f["n1_open_at_limit"].astype(bool)
    f = f.merge(market[["date", "sentiment", "tier"]], on="date", how="left")
    return f, market


def pick(df: pd.DataFrame, score_col: str, min_score: float | None = MIN_SCORE) -> pd.DataFrame:
    d = df if min_score is None else df[df[score_col] >= min_score]
    d = d.sort_values(["date", score_col, "amount"], ascending=[True, False, False])
    d = d.groupby("date").head(C.MAX_PICKS).copy()
    d["rank"] = d.groupby("date").cumcount() + 1
    return d


def pick_stats(p: pd.DataFrame, n_days: int) -> dict:
    b = p[p["buyable"]]
    return {
        "名单只数": int(len(p)), "有名单的天数占比%": round(p["date"].nunique() / n_days * 100, 1),
        "命中率%": round(p["hit"].mean() * 100, 2) if len(p) else None,
        "可买比例%": round(p["buyable"].mean() * 100, 2) if len(p) else None,
        "可买样本命中率%": round(b["hit"].mean() * 100, 2) if len(b) else None,
        "可买样本毛收益%": round(b["ret_open_open"].mean() * 100, 3) if len(b) else None,
        "可买样本净收益%": round((b["ret_open_open"].mean() - ROUND_TRIP_COST) * 100, 3) if len(b) else None,
        "拿到断板次日开盘卖(净)%": round((b["ret_hold"].mean() - ROUND_TRIP_COST) * 100, 3) if len(b) else None,
        "拿到断板当天尾盘卖(净)%": round((b["ret_hold_close"].mean() - ROUND_TRIP_COST) * 100, 3) if len(b) else None,
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    f, market = load()
    parts, aucs = [], []
    for y in TEST_YEARS:
        tr, te = f[f["year"] < y], f[f["year"] == y].copy()
        rule = RuleScorer().fit(tr)
        ml = MLScorer().fit(tr)
        te["s_rule"] = rule.score(te)
        te["p_ml"] = ml.prob(te)
        te["s_ml"] = ml.score(te)
        # 收益模型:只用买得到的样本训练;收益两头截断,免得个别极端值带偏
        trb = tr[tr["buyable"] & tr["ret_open_open"].notna()]
        reg = HistGradientBoostingRegressor(**PARAMS).fit(matrix(trb), trb["ret_open_open"].clip(-0.15, 0.15))
        grid = np.quantile(reg.predict(matrix(trb)), np.linspace(0, 1, 101))
        te["e_ret"] = reg.predict(matrix(te))
        te["s_ml_ret"] = np.clip(np.searchsorted(grid, te["e_ret"], side="right") - 1, 0, 100).astype(float)
        aucs.append({"年": y, "训练样本": len(tr), "检验样本": len(te),
                     "规则版AUC": round(roc_auc_score(te["hit"], te["s_rule"]), 4),
                     "机器学习版AUC": round(roc_auc_score(te["hit"], te["p_ml"]), 4)})
        parts.append(te)
    t = pd.concat(parts, ignore_index=True)
    t.to_parquet(C.DATA / "research_preds.parquet", index=False)  # 逐年滚动的样本外预测,留着做进一步分析
    print(pd.DataFrame(aucs).to_string(index=False))

    n_days = t["date"].nunique()
    base = {"全部涨停股连板率%": round(t["hit"].mean() * 100, 2),
            "随机选5只连板率%": round(t.groupby("date")["hit"].mean().mean() * 100, 2),
            "全部可买样本毛收益%": round(t[t["buyable"]]["ret_open_open"].mean() * 100, 3),
            "一买一卖成本%": round(ROUND_TRIP_COST * 100, 3)}
    print("\n基准(2019 至 2022):", base)

    versions = {"rule": "s_rule", "ml": "s_ml", "ml_ret": "s_ml_ret"}
    picks = {k: pick(t, col) for k, col in versions.items()}
    rows = [{"版本": k, **pick_stats(p, n_days)} for k, p in picks.items()]
    print("\n" + pd.DataFrame(rows).to_string(index=False))

    by_year = []
    for k, p in picks.items():
        for y in TEST_YEARS:
            ty = t[t["year"] == y]
            by_year.append({"版本": k, "年": y, "基准连板率%": round(ty["hit"].mean() * 100, 2),
                            **pick_stats(p[p["year"] == y], ty["date"].nunique())})
    print("\n" + pd.DataFrame(by_year).to_string(index=False))

    by_streak, by_tier = [], []
    for k, p in picks.items():
        g = p["streak"].clip(upper=3).map({1: "首板", 2: "2 板", 3: "3 板及以上"})
        for name, d in p.groupby(g):
            by_streak.append({"版本": k, "分组": name, "只数": len(d), "命中率%": round(d["hit"].mean() * 100, 2)})
        for name, d in p.groupby("tier"):
            by_tier.append({"版本": k, "情绪": name, "只数": len(d), "命中率%": round(d["hit"].mean() * 100, 2),
                            "可买样本毛收益%": round(d[d["buyable"]]["ret_open_open"].mean() * 100, 3)})
    print("\n" + pd.DataFrame(by_streak).to_string(index=False))
    print("\n" + pd.DataFrame(by_tier).to_string(index=False))

    # 模拟账户:2019 至 2022 连续跑
    con = connect()
    codes = sorted(set().union(*[set(p["code"]) for p in picks.values()]))
    bars = con.execute(f"""
        select date, code, open, close, hfq_factor, limit_c, is_limit_up, open_at_limit, open_at_down, is_limit_down
        from bars where date >= date '{TEST_YEARS[0]}-01-01' and code in (select unnest(?))
    """, [codes]).df()
    con.close()
    bars["date"] = pd.to_datetime(bars["date"])
    cal = [d for d in market["date"] if d.year >= TEST_YEARS[0]]
    tiers = dict(zip(market["date"], market["tier"]))
    hs = pd.read_csv(C.DATA / "hs300.csv", parse_dates=["date"])
    hs = hs[(hs["date"] >= cal[0]) & (hs["date"] <= cal[-1])]  # 只取测算期内
    bench = round((hs["close"].iloc[-1] / hs["close"].iloc[0] - 1) * 100, 2)
    sims = []
    out = C.ROOT / "docs" / "research"
    out.mkdir(parents=True, exist_ok=True)
    for k, p in picks.items():
        for rule, rname in (("break_close", "断板当天尾盘卖"), ("next_open", "断板次日开盘卖(原规则)")):
            for gate in (True, False):
                daily, trades = sim.run(p[["date", "code", "rank"]], bars, cal, tiers, use_gate=gate, sell_rule=rule)
                s = sim.summarize(daily, trades)
                sims.append({"版本": k, "卖出规则": rname, "情绪开关": "开" if gate else "关", **s})
                if gate and rule == C.SELL_RULE:
                    daily.to_csv(out / f"sim_{k}_daily.csv", index=False, encoding="utf-8-sig")
                    trades.to_csv(out / f"sim_{k}_trades.csv", index=False, encoding="utf-8-sig")
    print(f"\n模拟账户(2019 至 2022,同期沪深 300 {bench}%):")
    print(pd.DataFrame(sims).to_string(index=False))

    # 理论收益线:假设能在涨停当天按收盘价买到,连板不破一直拿,断板当天尾盘卖。买不到,仅作参考。
    theos = []
    for k, p in picks.items():
        td, tt = theory.run(p[["date", "code", "rank"]], bars, cal)
        td.to_csv(out / f"theory_{k}_daily.csv", index=False, encoding="utf-8-sig")
        s = theory.summarize(td, tt)
        yr = td.assign(y=td["date"].dt.year).groupby("y")["equity"].last()
        prev = [C.INITIAL_CASH] + yr.tolist()[:-1]
        s.update({f"{y}年%": round((v - p0) / C.INITIAL_CASH * 100, 1) for (y, v), p0 in zip(yr.items(), prev)})
        ladder = tt.groupby(tt["boards_held"].clip(upper=3))["ret"].agg(["size", "mean"])
        s["按多吃到的涨停数(0/1/2/3+):占比%"] = [round(v / len(tt) * 100, 1) for v in ladder["size"]]
        s["按多吃到的涨停数(0/1/2/3+):每笔净收益%"] = [round(v * 100, 2) for v in ladder["mean"]]
        theos.append({"版本": k, **s})
    print("\n理论收益线(假设涨停价能买到,实际买不到):")
    print(pd.DataFrame(theos).to_string(index=False))

    (out / "models.json").write_text(json.dumps(
        {"test_years": TEST_YEARS, "min_score": MIN_SCORE, "ml_params": PARAMS, "ml_features": FEATURES, "auc": aucs,
         "baseline": base, "picks": rows, "picks_by_year": by_year, "picks_by_streak": by_streak, "picks_by_tier": by_tier,
         "sim": sims, "theory": theos, "hs300_same_period_pct": bench}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n已写入", out / "models.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
