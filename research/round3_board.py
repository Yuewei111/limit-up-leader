"""第 2 步第三轮:换一种买法——次日在涨停价排队买入("打板接力"),能不能赚钱?(只用测算期)

做法:今天涨停的股票,明天如果再摸到涨停价就在涨停价买入;后天开盘卖出。
成交假设:明天最高价到过涨停价,并且全天有过低于涨停价的成交(不是一字板),就算买到了。
        这个假设偏乐观:真实排队时,封得快、封得死的好票往往排不到,炸板的坏票一定买得到。
成本:涨停价买入没有向上的滑点;卖出滑点 0.2% + 双边佣金 + 印花税,合计 0.35%。

A. 全部可成交样本的盈亏结构。
B. 专门训练一个"摸板后能不能封住"的模型,逐年滚动,看预测最有把握的那部分能不能赚钱。

输出: docs/research/round3_board.json
用法: python -m research.round3_board
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from pipeline import config as C
from pipeline.score_ml import FEATURES, PARAMS, matrix
from research.models import TEST_YEARS, load

COST = C.SLIPPAGE + 2 * C.COMMISSION + C.STAMP_DUTY_OLD


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    f, _ = load()
    out = {}
    d = f[f["n1_board_fill"].astype(bool)].copy()
    d["seal"] = d["hit"].astype(int)
    d["net"] = d["ret_board_open"] - COST

    a = {"全部涨停样本": int(len(f)), "次日摸到涨停价的比例%": round(f["n1_touch"].mean() * 100, 1),
         "可成交样本": int(len(d)), "可成交样本的封住比例%": round(d["seal"].mean() * 100, 1),
         "封住时的收益%": round(d[d.seal == 1]["ret_board_open"].mean() * 100, 2),
         "炸板时的收益%": round(d[d.seal == 0]["ret_board_open"].mean() * 100, 2),
         "平均净收益%": round(d["net"].mean() * 100, 2)}
    win, lose = d[d.seal == 1]["ret_board_open"].mean() - COST, d[d.seal == 0]["ret_board_open"].mean() - COST
    a["打平所需的封住比例%"] = round(-lose / (win - lose) * 100, 1)
    print("A.", a)
    by_year = d.groupby("year").agg(样本数=("net", "size"), 封住比例=("seal", "mean"), 净收益=("net", "mean"))
    by_year["封住比例"] = (by_year["封住比例"] * 100).round(1)
    by_year["净收益"] = (by_year["净收益"] * 100).round(2)
    print(by_year.to_string())
    out["structure"] = a
    out["by_year"] = by_year.reset_index().to_dict("records")

    print("\nB. 封板模型,逐年滚动")
    parts, aucs = [], []
    for y in TEST_YEARS:
        tr, te = d[d["year"] < y], d[d["year"] == y].copy()
        m = HistGradientBoostingClassifier(**PARAMS).fit(matrix(tr, FEATURES), tr["seal"])
        te["p_seal"] = m.predict_proba(matrix(te, FEATURES))[:, 1]
        # 第二个版本:加上次日开盘涨幅(9:25 之后才知道,但仍在摸板之前)
        cols = FEATURES + ["n1_open_gap_raw"]
        m2 = HistGradientBoostingClassifier(**PARAMS).fit(matrix(tr, cols), tr["seal"])
        te["p_seal_gap"] = m2.predict_proba(matrix(te, cols))[:, 1]
        aucs.append({"年": y, "训练样本": len(tr), "检验样本": len(te),
                     "AUC": round(roc_auc_score(te["seal"], te["p_seal"]), 4),
                     "AUC(加次日开盘涨幅)": round(roc_auc_score(te["seal"], te["p_seal_gap"]), 4)})
        parts.append(te)
    t = pd.concat(parts, ignore_index=True)
    print(pd.DataFrame(aucs).to_string(index=False))
    out["auc"] = aucs

    rows = []
    for col, name in (("p_seal", "收盘后出名单"), ("p_seal_gap", "次日开盘后出名单")):
        q = t.groupby("year")[col].rank(pct=True)  # 每年内部排位,避免不同年份的概率水平不同
        for lab, lo, hi in (("后 50%", 0, .5), ("50-80%", .5, .8), ("80-90%", .8, .9), ("90-95%", .9, .95), ("前 5%", .95, 1.0)):
            g = t[(q > lo) & (q <= hi)]
            r = {"版本": name, "预测排位": lab, "样本数": len(g), "封住比例%": round(g["seal"].mean() * 100, 1),
                 "净收益%": round(g["net"].mean() * 100, 2)}
            for y in TEST_YEARS:
                r[str(y)] = round(g[g["year"] == y]["net"].mean() * 100, 2)
            rows.append(r)
    print("\n" + pd.DataFrame(rows).to_string(index=False))
    out["buckets"] = rows

    (C.ROOT / "docs" / "research" / "round3_board.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
