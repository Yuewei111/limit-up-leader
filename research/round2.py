"""第 2 步第二轮:身位、卡位、板块接力等新因子能不能让"次日开盘买入"赚钱?(只用测算期)

A. 几种常见打法,直接按条件筛选,不训练任何东西,逐年看结果(2016 至 2022)。
B. 把新因子加进机器学习模型,逐年滚动检验(2019 至 2022):
     hit_v1   连板模型,第一轮的 31 个指标
     hit_v2   连板模型,加上第二轮的 31 个新因子
     ret_v2   收益模型,全部因子,收盘后就能出名单
     ret_gap  收益模型,另外用上"次日开盘涨幅"。名单要到次日 9:25 集合竞价出来才能定
C. 对 B 里的收益模型跑模拟账户。

收益口径:次日开盘买、再下一日开盘卖;净收益 = 毛收益 − 0.55% 成本。
输出: docs/research/round2.json
用法: python -m research.round2
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from pipeline import config as C
from pipeline import sim
from pipeline.db import connect
from pipeline.score_ml import FEATURES, FEATURES_V1, PARAMS, MLScorer, matrix
from research.models import ROUND_TRIP_COST, TEST_YEARS, load, pick, pick_stats

PLAYS = {
    "全部涨停股(对照)": lambda f: f["streak"] >= 1,
    "总龙头:全市场最高板,且只有它一只": lambda f: f["is_mkt_top"] & (f["n_tier"] == 1) & (f["streak"] >= 3),
    "板块龙头:板块内最高板(≥2 板),板块当天涨停 ≥ 3 只": lambda f: (f["is_sec_top"] == True) & (f["streak"] >= 2) & (f["sec_n_up"] >= 3),  # noqa: E712
    "同板块接力:板块龙头 ≥ 3 板且今天晋级,买板块里的首板": lambda f: (f["sec_leader_adv"] == True) & (f["sec_max_streak"] >= 3) & (f["streak"] == 1),  # noqa: E712
    "同板块接力:同上,买板块里的 2 板": lambda f: (f["sec_leader_adv"] == True) & (f["sec_max_streak"] >= 3) & (f["streak"] == 2),  # noqa: E712
    "卡位:同高度 ≥ 2 只里封得最死的那只(≥2 板)": lambda f: (f["streak"] >= 2) & (f["n_tier"] >= 2) & (f["seal_rank_tier"] == 0),
    "独苗:这个高度只有它一只(≥2 板)": lambda f: f["is_sole_tier"] == True,  # noqa: E712
    "换手板:≥2 板,换手率比昨天放大一倍以上": lambda f: (f["streak"] >= 2) & (f["turn_vs_prev"] >= 2),
    "缩量加速:≥2 板,换手率比昨天缩一半以上": lambda f: (f["streak"] >= 2) & (f["turn_vs_prev"] <= 0.5),
    "反包:断板后 10 天内再涨停": lambda f: f["is_rebound"] == True,  # noqa: E712
    "首板 + 板块最强(当天涨停家数第一的板块)": lambda f: (f["streak"] == 1) & (f["sec_up_rank"] == 1) & (f["sec_n_up"] >= 5),
    "首板 + 放量(成交额放大 3 倍以上)+ 一年新高": lambda f: (f["streak"] == 1) & (f["amt_ratio"] >= 3) & (f["pos250"] >= 0.999),
    "晋级率高:本高度今日晋级率 ≥ 50%(≥2 板)": lambda f: (f["streak"] >= 2) & (f["promo_rate"] >= 0.5),
    "高位退潮次日:昨日最高板今天没晋级,买今天的首板": lambda f: (f["top_prev_cont"] == 0) & (f["streak"] == 1),
}
# 用到次日开盘涨幅的打法(次日 9:25 才能决定)
PLAYS_GAP = {
    "弱转强:今天是换手板(振幅 ≥ 8%),次日高开 2% 到 6%": lambda f: (f["amplitude"] >= 0.08) & f["n1_open_gap_raw"].between(0.02, 0.06),
    "龙头低开:≥3 板,次日低开 3% 以上": lambda f: (f["streak"] >= 3) & (f["n1_open_gap_raw"] <= -0.03),
    "龙头平开:≥3 板,次日开盘 −1% 到 +2%": lambda f: (f["streak"] >= 3) & f["n1_open_gap_raw"].between(-0.01, 0.02),
    "首板低开:首板,次日低开 3% 以上": lambda f: (f["streak"] == 1) & (f["n1_open_gap_raw"] <= -0.03),
}


def play_row(name: str, d: pd.DataFrame, years: list[int], col: str = "ret_open_open") -> dict:
    """col: ret_open_open = 次日开盘买、再下一日开盘卖;ret_hold = 连板不破一直拿,断板次日开盘卖。"""
    b = d[d["buyable"] & d[col].notna()]
    row = {"打法": name, "样本数": int(len(d)), "连板率%": round(d["hit"].mean() * 100, 1) if len(d) else None,
           "可买比例%": round(d["buyable"].mean() * 100, 1) if len(d) else None,
           "可买样本连板率%": round(b["hit"].mean() * 100, 1) if len(b) else None,
           "净收益%": round((b[col].mean() - ROUND_TRIP_COST) * 100, 2) if len(b) else None,
           "赚钱比例%": round((b[col] > ROUND_TRIP_COST).mean() * 100, 1) if len(b) else None}
    pos = 0
    for y in years:
        by = b[b["year"] == y]
        v = (by[col].mean() - ROUND_TRIP_COST) * 100 if len(by) >= 20 else np.nan
        row[str(y)] = round(v, 2) if v == v else None
        pos += int(v == v and v > 0)
    row["净收益为正的年数"] = pos
    return row


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 320)
    pd.set_option("display.max_colwidth", 60)
    f, market = load()
    years = sorted(f["year"].unique())
    out = {}

    print("A. 常见打法,按条件直接筛选(2016 至 2022)")
    rows = [play_row(n, f[fn(f)], years) for n, fn in PLAYS.items()]
    rows += [play_row("[需次日开盘] " + n, f[fn(f)], years) for n, fn in PLAYS_GAP.items()]
    print(pd.DataFrame(rows).to_string(index=False))
    out["plays"] = rows

    print("\nA2. 同样的打法,改成:连板不破一直拿,断板的下一个交易日开盘卖")
    rows = [play_row(n, f[fn(f)], years, "ret_hold") for n, fn in PLAYS.items()]
    rows += [play_row("[需次日开盘] " + n, f[fn(f)], years, "ret_hold") for n, fn in PLAYS_GAP.items()]
    print(pd.DataFrame(rows).to_string(index=False))
    out["plays_hold"] = rows
    print("\nA3. 同样的打法,改成:连板不破一直拿,断板当天尾盘卖(买入当天不能卖)")
    rows = [play_row(n, f[fn(f)], years, "ret_hold_close") for n, fn in PLAYS.items()]
    rows += [play_row("[需次日开盘] " + n, f[fn(f)], years, "ret_hold_close") for n, fn in PLAYS_GAP.items()]
    print(pd.DataFrame(rows).to_string(index=False))
    out["plays_hold_close"] = rows
    hb = f[f["buyable"] & f["ret_hold"].notna()]
    ladder = hb.groupby(hb["boards_held"].clip(upper=5)).agg(笔数=("ret_hold", "size"), 平均毛收益=("ret_hold", "mean"))
    ladder["占比%"] = (ladder["笔数"] / len(hb) * 100).round(1)
    ladder["平均毛收益%"] = (ladder.pop("平均毛收益") * 100).round(2)
    print("\n买入后吃到几个涨停(5 表示 5 个及以上):\n" + ladder.to_string())
    out["hold_ladder"] = ladder.reset_index().to_dict("records")

    print("\nB. 机器学习,逐年滚动")
    gap_cols = FEATURES + ["n1_open_gap_raw"]
    parts, aucs = [], []
    for y in TEST_YEARS:
        tr, te = f[f["year"] < y], f[f["year"] == y].copy()
        m1, m2 = MLScorer(FEATURES_V1).fit(tr), MLScorer(FEATURES).fit(tr)
        te["p_v1"], te["p_v2"] = m1.prob(te), m2.prob(te)
        te["s_hit_v2"] = m2.score(te)
        trb = tr[tr["buyable"] & tr["ret_open_open"].notna()]
        ytr = trb["ret_open_open"].clip(-0.15, 0.15)
        for name, cols in (("ret_v2", FEATURES), ("ret_gap", gap_cols)):
            reg = HistGradientBoostingRegressor(**PARAMS).fit(matrix(trb, cols), ytr)
            grid = np.quantile(reg.predict(matrix(trb, cols)), np.linspace(0, 1, 101))
            te[f"e_{name}"] = reg.predict(matrix(te, cols))
            te[f"s_{name}"] = np.clip(np.searchsorted(grid, te[f"e_{name}"], side="right") - 1, 0, 100).astype(float)
        # 以"持有口径"的收益为目标再训练一个
        trh = tr[tr["buyable"] & tr["ret_hold"].notna()]
        reg = HistGradientBoostingRegressor(**PARAMS).fit(matrix(trh, FEATURES), trh["ret_hold"].clip(-0.2, 0.5))
        grid = np.quantile(reg.predict(matrix(trh, FEATURES)), np.linspace(0, 1, 101))
        te["e_ret_hold"] = reg.predict(matrix(te, FEATURES))
        te["s_ret_hold"] = np.clip(np.searchsorted(grid, te["e_ret_hold"], side="right") - 1, 0, 100).astype(float)
        # 以"断板当天尾盘卖"的收益为目标再训练一个
        trc = tr[tr["buyable"] & tr["ret_hold_close"].notna()]
        reg = HistGradientBoostingRegressor(**PARAMS).fit(matrix(trc, FEATURES), trc["ret_hold_close"].clip(-0.2, 0.5))
        grid = np.quantile(reg.predict(matrix(trc, FEATURES)), np.linspace(0, 1, 101))
        te["e_ret_hc"] = reg.predict(matrix(te, FEATURES))
        te["s_ret_hc"] = np.clip(np.searchsorted(grid, te["e_ret_hc"], side="right") - 1, 0, 100).astype(float)
        aucs.append({"年": y, "hit_v1 AUC": round(roc_auc_score(te["hit"], te["p_v1"]), 4),
                     "hit_v2 AUC": round(roc_auc_score(te["hit"], te["p_v2"]), 4)})
        parts.append(te)
    t = pd.concat(parts, ignore_index=True)
    t.to_parquet(C.DATA / "research_preds_round2.parquet", index=False)
    print(pd.DataFrame(aucs).to_string(index=False))
    out["auc"] = aucs

    # 收益模型:按预测值的百分位看真实净收益
    tb = t[t["buyable"]]
    bucket_rows = []
    for name in ("ret_v2", "ret_gap", "ret_hold", "ret_hc"):
        rc = {"ret_hold": "ret_hold", "ret_hc": "ret_hold_close"}.get(name, "ret_open_open")  # 各自按自己训练时的收益口径来评
        q = tb[f"e_{name}"].rank(pct=True)
        for lab, lo, hi in (("后 50%", 0, .5), ("50-80%", .5, .8), ("80-90%", .8, .9), ("90-95%", .9, .95), ("95-98%", .95, .98), ("前 2%", .98, 1.0)):
            d = tb[(q > lo) & (q <= hi)]
            r = {"模型": name, "预测排位": lab, "样本数": len(d), "连板率%": round(d["hit"].mean() * 100, 1),
                 "净收益%": round((d[rc].mean() - ROUND_TRIP_COST) * 100, 2)}
            for y in TEST_YEARS:
                r[str(y)] = round((d[d["year"] == y][rc].mean() - ROUND_TRIP_COST) * 100, 2)
            bucket_rows.append(r)
    print("\n" + pd.DataFrame(bucket_rows).to_string(index=False))
    out["ret_model_buckets"] = bucket_rows

    # 每天名单 + 模拟账户
    n_days = t["date"].nunique()
    picks = {"hit_v2": pick(t, "s_hit_v2"), "ret_v2": pick(t, "s_ret_v2", 90), "ret_hold": pick(t, "s_ret_hold", 90),
             "ret_hc": pick(t, "s_ret_hc", 90),
             "ret_gap": pick(t[t["buyable"]], "s_ret_gap", 90)}
    prow = [{"版本": k, **pick_stats(p, n_days)} for k, p in picks.items()]
    print("\n" + pd.DataFrame(prow).to_string(index=False))
    out["picks"] = prow

    con = connect()
    codes = sorted(set().union(*[set(p["code"]) for p in picks.values()]))
    bars = con.execute(f"""
        select date, code, open, close, hfq_factor, limit_c, is_limit_up, open_at_limit, open_at_down, is_limit_down
        from bars where date >= date '{TEST_YEARS[0]}-01-01' and code in (select unnest(?))
    """, [codes]).df()
    con.close()
    bars["date"] = pd.to_datetime(bars["date"])
    cal = [d for d in market["date"] if d.year >= TEST_YEARS[0]]
    sims = []
    for k, p in picks.items():
        for rule in ("break_close", "next_open"):
            daily, trades = sim.run(p[["date", "code", "rank"]], bars, cal, None, use_gate=False, sell_rule=rule)
            s = sim.summarize(daily, trades)
            yr = daily.assign(y=daily["date"].dt.year).groupby("y")["equity"].agg(["first", "last"])
            prev = [C.INITIAL_CASH] + yr["last"].tolist()[:-1]
            s.update({f"{y}年%": round((yr.loc[y, "last"] / p0 - 1) * 100, 1) for y, p0 in zip(yr.index, prev)})
            sims.append({"版本": k, "卖出": "断板尾盘" if rule == "break_close" else "次日开盘", **s})
    print("\n模拟账户(2019 至 2022,不设情绪开关):")
    print(pd.DataFrame(sims).to_string(index=False))
    out["sim"] = sims

    (C.ROOT / "docs" / "research" / "round2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
