"""第 2 步第七轮:把时间轴上每一段的收益都量一遍,看交易规则还有没有可改的余地。(只用测算期)

一只股票从"摸到涨停价"开始,能买卖的时间点只有这几个:
  T 日盘中摸到涨停价(打板买入) → T 日收盘 → T+1 开盘 → T+1 收盘 → T+2 开盘
任何交易规则都是在这些点里选一个买、选一个卖。这里把每一段的平均收益都算出来。

A. 全部主板股票、所有摸到涨停价且不是一字板的日子(打板买得到的),按"封住后是第几板"分组。
B. 封住之后各段的收益,按机器学习版的连板概率分组(用第二轮存下的样本外预测)。

成本:打板买入没有向上的滑点,一买一卖 0.35%;开盘买入的一买一卖 0.55%。
输出: docs/research/round7_board_all.json
用法: python -m research.round7_board_all
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from pipeline import config as C
from pipeline.db import connect

COST_BOARD = C.SLIPPAGE + 2 * C.COMMISSION + C.STAMP_DUTY_OLD
COST_OPEN = 2 * C.SLIPPAGE + 2 * C.COMMISSION + C.STAMP_DUTY_OLD


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 320)
    con = connect()
    a = con.execute(f"""
        with x as (
            select date, code, eligible, is_limit_up, is_broken, is_one_word,
                   coalesce(lag(streak) over w, 0) + 1 as board_no,          -- 如果封住,这是第几板
                   limit_c / 100.0 * coalesce(hfq_factor, 1) as adj_limit,
                   close * coalesce(hfq_factor, 1) as ac,
                   lead(open * coalesce(hfq_factor, 1)) over w as o1,
                   lead(date, 2) over w as d2
            from bars window w as (partition by code order by date))
        select least(board_no, 4) as 第几板, count(*) as 可买到的次数,
               round(avg(cast(is_limit_up as int)) * 100, 1) as 封住比例,
               round(avg(o1 / adj_limit - 1) filter (where is_limit_up) * 100, 2) as 封住时收益,
               round(avg(o1 / adj_limit - 1) filter (where not is_limit_up) * 100, 2) as 炸板时收益,
               round((avg(o1 / adj_limit - 1) - {COST_BOARD}) * 100, 2) as 平均净收益
        from x
        where eligible and (is_limit_up or is_broken) and not is_one_word
          and date >= date '{C.RESEARCH_START}' and d2 < date '{C.HOLDOUT_START}'
        group by 1 order by 1
    """).df()
    win = a["封住时收益"] / 100 - COST_BOARD
    lose = a["炸板时收益"] / 100 - COST_BOARD
    a["打平所需封住比例"] = (-lose / (win - lose) * 100).round(1)
    a["第几板"] = a["第几板"].map({1: "首板", 2: "2 板", 3: "3 板", 4: "4 板及以上"})
    print("A. 打板买入(摸到涨停价时买,下一日开盘卖)\n" + a.to_string(index=False))

    t = pd.read_parquet(C.DATA / "research_preds_round2.parquet")
    g = pd.qcut(t["p_v2"], 5, labels=["最低", "较低", "中间", "较高", "最高"])
    buy = t[t["buyable"]]
    b = pd.DataFrame({
        "样本数": t.groupby(g, observed=True).size(),
        "连板率%": (t.groupby(g, observed=True)["hit"].mean() * 100).round(1),
        "①收盘→次日开盘(买不到)%": (t.groupby(g, observed=True)["n1_open_gap_raw"].mean() * 100).round(2),
        "次日开盘可买比例%": (t.groupby(g, observed=True)["buyable"].mean() * 100).round(1),
        "②次日开盘→再下一日开盘(毛)%": (buy.groupby(g[buy.index], observed=True)["ret_open_open"].mean() * 100).round(2),
        "②扣成本后%": ((buy.groupby(g[buy.index], observed=True)["ret_open_open"].mean() - COST_OPEN) * 100).round(2),
        "③次日开盘买、连板不破一直拿(净)%": ((buy.groupby(g[buy.index], observed=True)["ret_hold"].mean() - COST_OPEN) * 100).round(2),
    })
    print("\nB. 今天已封住涨停的股票,之后各段的收益(按模型的连板概率分 5 组,2019 至 2022)\n" + b.to_string())
    con.close()

    (C.ROOT / "docs" / "research" / "round7_board_all.json").write_text(json.dumps(
        {"board_entry": a.to_dict("records"), "segments_by_prob": b.reset_index(names="连板概率").to_dict("records")},
        ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
