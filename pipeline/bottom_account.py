"""底部放量模型的模拟账户(正式版)。

2026-11-17 审查后重写,改了三处:
  1. 逐日盯市:持仓每天按收盘价估值。旧算法把持仓一直按成本记账、卖出才确认盈亏,回撤和波动都被低估。
  2. 资金顺序:当天买入只能用开盘前就有的现金。卖出发生在收盘,收到的钱第二天才能用。
     旧算法先结算再买入,等于用了还没到手的钱。
  3. 下注金额按前一天收盘后的总资产算,不用当天才知道的数。

约定:
  trades   已按"先买谁"排好序(同一天内靠前的先买)。必须有的列:
             code       股票代码
             buy_date   买入日(盘中买)
             sell_date  卖出日(收盘卖)
             ret        从买入价到卖出价的毛收益(不含成本)
             mark_id    盯市时在 marks 里用哪一列(个股就是代码;基准账户用指数那一列)
             mark_base  买入价在 mark_id 那一列的口径下是多少(个股 = 复权买入价)
  marks    每天的盯市价格:索引是交易日,列是 mark_id;停牌日沿用前一天的值
  cal      交易日列表(升序)
分批卖出的卖法(涨 20%、30% 各卖三分之一)在持有期间仍按全仓盯市,最后一次性按 ret 结算,是近似。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def run_account(trades: pd.DataFrame, cal: list, marks: pd.DataFrame, stake: float = 0.02, cost=0.0055,
                min_stake: float = 0.001) -> dict:
    n = len(cal)
    idx = {d: i for i, d in enumerate(cal)}
    buy_i = trades["buy_date"].map(idx).to_numpy()
    sell_i = trades["sell_date"].map(idx).to_numpy()
    ret = trades["ret"].to_numpy(dtype=float)
    cost = np.broadcast_to(np.asarray(cost, dtype=float), (len(trades),))   # 可以每笔不同(印花税中途调整过)
    code = trades["code"].to_numpy()
    base = trades["mark_base"].to_numpy(dtype=float)
    col = marks.columns.get_indexer(trades["mark_id"])
    if (col < 0).any():
        raise KeyError("有交易的 mark_id 不在 marks 的列里")
    if np.isnan(buy_i.astype(float)).any() or np.isnan(sell_i.astype(float)).any():
        raise KeyError("有交易的买入日或卖出日不在交易日列表里")
    M = marks.reindex(cal).ffill().to_numpy(dtype=float)

    by_day: dict[int, list[int]] = {}
    for j, b in enumerate(buy_i):
        by_day.setdefault(int(b), []).append(j)

    cash, equity_prev = 1.0, 1.0
    pos: list[tuple[int, float, int]] = []          # (卖出日序号, 买入金额, 交易序号)
    curve, expo = np.empty(n), np.empty(n)
    taken = np.zeros(len(trades), dtype=bool)
    turnover = 0.0
    for d in range(n):
        # 盘中:买入。只能用开盘前就有的现金,金额按昨天收盘后的总资产算。
        held = {code[p[2]] for p in pos}
        for j in by_day.get(d, ()):
            if code[j] in held:
                continue
            amt = min(stake * equity_prev, cash)
            if amt < min_stake * equity_prev:
                continue
            cash -= amt
            turnover += amt
            pos.append((int(sell_i[j]), amt, j))
            held.add(code[j])
            taken[j] = True
        # 收盘:到期的卖出,钱记入现金(明天才能用来买)
        for p in [p for p in pos if p[0] == d]:
            cash += p[1] * (1 + ret[p[2]] - cost[p[2]])
            pos.remove(p)
        # 收盘:剩下的持仓按收盘价估值
        value = 0.0
        for _, amt, j in pos:
            px = M[d, col[j]]
            value += amt * (px / base[j] if np.isfinite(px) and base[j] > 0 else 1.0)
        total = cash + value
        curve[d], expo[d] = total, (value / total if total > 0 else 0.0)
        equity_prev = total
    return {"curve": pd.Series(curve, index=cal), "expo": pd.Series(expo, index=cal), "taken": taken, "turnover": turnover}


def summarize(curve: pd.Series, trading_days: int = 244) -> dict:
    """累计、年化、最大回撤、年化波动、夏普(无风险利率按 0)、逐年。"""
    r = curve.pct_change().dropna()
    years = max((curve.index[-1] - curve.index[0]).days / 365.25, 1e-9)
    yr = curve.groupby(curve.index.year).last()
    prev = [1.0] + yr.tolist()[:-1]
    vol = float(r.std() * np.sqrt(trading_days))
    return {"cum": round(float(curve.iloc[-1] - 1) * 100, 1), "ann": round(float(curve.iloc[-1] ** (1 / years) - 1) * 100, 1),
            "dd": round(float((curve / curve.cummax() - 1).min()) * 100, 1), "vol": round(vol * 100, 1),
            "sharpe": round(float(r.mean() / r.std() * np.sqrt(trading_days)), 2) if r.std() > 0 else None,
            "years": {str(int(y)): round(float(v / p - 1) * 100, 1) for (y, v), p in zip(yr.items(), prev)}}
