"""理论收益线:假设名单里的股票能在出信号当天按收盘价(涨停价)买到。

!!! 这条线是买不到的。涨停股收盘时封死在涨停价,排队也基本成交不了。
它只用来回答一个问题:"模型的预测如果能变现,值多少钱?"
网站上必须和真实可交易的模拟账户并排展示,并标注"无法成交,仅作参考",不能当作业绩。

规则(除了买入点,其余和模拟账户一致):
  买入    出信号当天按收盘价买入(这一步现实中做不到)
  卖出    连板不破一直拿;哪天收盘没封住涨停(断板),当天尾盘按收盘价卖出;收盘跌停或停牌则顺延
  仓位    每只投入初始资金的 20%,最多同时持有 5 只;同一天先卖后买
  成本    买入佣金 + 卖出佣金 + 印花税 + 卖出滑点(按涨停价买入,没有向上的滑点)
  不滚动复利:赚到的钱不再投入,每只的本金固定。原因是这条线平均每笔赚几个点,
  如果利滚利,几年下来会变成天文数字,没有参考意义,还容易让人误以为是真实业绩。
"""
from __future__ import annotations

import pandas as pd

from pipeline import config as C
from pipeline.sim import Bars, stamp_duty


def run(picks: pd.DataFrame, bars: pd.DataFrame, calendar: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    picks    列 date, code, rank:date 是信号日
    bars     列 date, code, close, hfq_factor, is_limit_up, is_limit_down(其余 Bars.COLS 缺了也行)
    calendar 区间内全部交易日,升序
    返回 (每日净值表, 交易记录表)
    """
    for c in Bars.COLS:
        if c not in bars.columns:
            bars = bars.assign(**{c: False if c.startswith(("is_", "open_at")) else 0.0})
    B = Bars(bars)
    by_day = {d: g.sort_values("rank")["code"].tolist() for d, g in picks.groupby("date")}
    stake = C.INITIAL_CASH * C.POSITION_PCT
    pos: dict[str, dict] = {}
    realized, daily, trades = 0.0, [], []

    for d in calendar:
        # 尾盘先卖:持仓里今天没封住涨停的
        for code in list(pos):
            p = pos[code]
            b = B.get(code, d)
            if b is None or b["is_limit_up"] or b["is_limit_down"]:
                if b is not None:
                    p["last"] = b["close"] * (b["hfq_factor"] or 1.0)
                continue
            adj = b["close"] * (b["hfq_factor"] or 1.0)
            ret = adj * (1 - C.SLIPPAGE) * (1 - C.COMMISSION - stamp_duty(d)) / (p["buy"] * (1 + C.COMMISSION)) - 1
            realized += stake * ret
            trades.append({"code": code, "buy_date": p["date"], "sell_date": d, "boards_held": p["boards"],
                           "ret": ret, "pnl": round(stake * ret, 2)})
            del pos[code]
        for p in pos.values():  # 还拿着的:今天又吃到一个涨停
            if p["date"] != d:
                b = B.get(p["code"], d)
                if b is not None and b["is_limit_up"]:
                    p["boards"] += 1
        # 尾盘再买:今天的名单
        for code in by_day.get(d, []):
            b = B.get(code, d)
            if code in pos or len(pos) >= C.MAX_POSITIONS or b is None:
                continue
            adj = b["close"] * (b["hfq_factor"] or 1.0)
            pos[code] = {"code": code, "date": d, "buy": adj, "last": adj, "boards": 0}
        unreal = sum(stake * (p["last"] / p["buy"] - 1) for p in pos.values())
        daily.append({"date": d, "equity": C.INITIAL_CASH + realized + unreal, "n_pos": len(pos)})
    return pd.DataFrame(daily), pd.DataFrame(trades)


def summarize(daily: pd.DataFrame, trades: pd.DataFrame) -> dict:
    eq = daily["equity"]
    years = len(daily) / 244
    total = eq.iloc[-1] / C.INITIAL_CASH - 1
    return {
        "累计收益(不复利)%": round(total * 100, 1),
        "平均每年(不复利)%": round(total / years * 100, 1),
        "最大回撤(占初始资金)%": round(((eq - eq.cummax()) / C.INITIAL_CASH).min() * 100, 1),
        "交易笔数": int(len(trades)),
        "胜率%": round((trades["ret"] > 0).mean() * 100, 1) if len(trades) else None,
        "平均每笔净收益%": round(trades["ret"].mean() * 100, 2) if len(trades) else None,
        "平均每笔多吃到的涨停数": round(trades["boards_held"].mean(), 2) if len(trades) else None,
    }
