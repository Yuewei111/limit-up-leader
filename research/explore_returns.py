"""第 2 步补充:连板预测得准,为什么模拟账户还亏?(只用测算期的样本外预测)

读 research.models 存下的逐年滚动预测(2019 至 2022),回答三个问题:
  1. 连板概率越高的股票,次日开盘买入的收益是不是越好?
  2. 收益模型预测最好的那一小撮,扣掉成本后能不能赚钱?
  3. 钱亏在哪一段:隔夜(收盘到次日开盘)还是买入之后?

输出: docs/research/explore_returns.json
用法: python -m research.explore_returns(要先跑 research.models)
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from pipeline import config as C

COST = 2 * C.SLIPPAGE + 2 * C.COMMISSION + C.STAMP_DUTY_OLD


def table(t: pd.DataFrame, g) -> pd.DataFrame:
    b = t[t["buyable"]]
    gb = g[b.index] if not isinstance(g, str) else g
    return pd.DataFrame({
        "样本数": t.groupby(g, observed=True).size(),
        "连板率%": t.groupby(g, observed=True)["hit"].mean() * 100,
        "隔夜溢价%": t.groupby(g, observed=True)["n1_open_gap_raw"].mean() * 100,
        "可买比例%": t.groupby(g, observed=True)["buyable"].mean() * 100,
        "可买样本隔夜溢价%": b.groupby(gb, observed=True)["n1_open_gap_raw"].mean() * 100,
        "可买样本毛收益%": b.groupby(gb, observed=True)["ret_open_open"].mean() * 100,
        "可买样本净收益%": (b.groupby(gb, observed=True)["ret_open_open"].mean() - COST) * 100,
        "可买样本赚钱比例%": (b["ret_open_open"] > COST).groupby(gb, observed=True).mean() * 100,
    }).round(2)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    t = pd.read_parquet(C.DATA / "research_preds.parquet")
    out = {}

    print("一、按机器学习版的连板概率分 10 组(1 最低,10 最高)")
    a = table(t, pd.qcut(t["p_ml"], 10, labels=range(1, 11)))
    print(a.to_string())
    out["by_prob_decile"] = a.reset_index(names="组").to_dict("records")

    print("\n二、按收益模型的预测值分组(百分位)")
    q = t["e_ret"].rank(pct=True)
    g = pd.cut(q, [0, .5, .8, .9, .95, .98, .99, 1.0], labels=["后 50%", "50-80%", "80-90%", "90-95%", "95-98%", "98-99%", "前 1%"])
    b = table(t, g)
    print(b.to_string())
    out["by_pred_return"] = b.reset_index(names="组").to_dict("records")
    top = t[q > 0.95]
    yr = (top[top["buyable"]].groupby("year")["ret_open_open"].agg(["size", "mean"]))
    yr["净收益%"] = ((yr["mean"] - COST) * 100).round(2)
    print("收益模型前 5% 逐年:\n" + yr.to_string())
    out["top5pct_by_year"] = yr.reset_index().to_dict("records")

    print("\n三、按连板数分组")
    c = table(t, t["streak"].clip(upper=4).map({1: "首板", 2: "2 板", 3: "3 板", 4: "4 板及以上"}))
    print(c.to_string())
    out["by_streak"] = c.reset_index(names="组").to_dict("records")

    (C.ROOT / "docs" / "research" / "explore_returns.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
