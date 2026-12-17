"""理论收益线的单元测试。

!!! 本文件里的所有行情都是手写的测试数据,不是真实行情,只在内存里使用,不得进入研究和网站。
"""
import pandas as pd
import pytest

from pipeline import config as C
from pipeline import theory

D = [pd.Timestamp(2000, 1, 3) + pd.Timedelta(days=i) for i in range(5)]
STAKE = C.INITIAL_CASH * C.POSITION_PCT


def bar(code, day, close, up=False, down=False, factor=1.0):
    """测试数据:一行日线。"""
    return {"date": D[day], "code": code, "close": close, "hfq_factor": factor, "is_limit_up": up, "is_limit_down": down}


def net(buy, sell):
    return sell * (1 - C.SLIPPAGE) * (1 - C.COMMISSION - C.STAMP_DUTY_OLD) / (buy * (1 + C.COMMISSION)) - 1


def picks(*rows):
    return pd.DataFrame([{"date": D[d], "code": c, "rank": r} for d, c, r in rows])


def test_sell_at_close_on_break_day():
    # 测试数据:第 0 天涨停收 11.00 买入;第 1 天没封住,收 11.30 → 当天尾盘卖
    bars = pd.DataFrame([bar("A", 0, 11.0, up=True), bar("A", 1, 11.3), bar("A", 2, 11.0)])
    daily, trades = theory.run(picks((0, "A", 1)), bars, D[:3])
    assert trades.iloc[0]["sell_date"] == D[1] and trades.iloc[0]["boards_held"] == 0
    assert trades.iloc[0]["ret"] == pytest.approx(net(11.0, 11.3))
    assert daily["equity"].iloc[-1] == pytest.approx(C.INITIAL_CASH + STAKE * net(11.0, 11.3))


def test_hold_through_streak():
    # 测试数据:买入后又连两个涨停,第 3 天断板收 14.00 → 第 3 天尾盘卖,多吃到 2 个涨停
    bars = pd.DataFrame([bar("A", 0, 11.0, up=True), bar("A", 1, 12.1, up=True), bar("A", 2, 13.31, up=True),
                         bar("A", 3, 14.0), bar("A", 4, 13.0)])
    _, trades = theory.run(picks((0, "A", 1)), bars, D)
    assert trades.iloc[0]["sell_date"] == D[3] and trades.iloc[0]["boards_held"] == 2
    assert trades.iloc[0]["ret"] == pytest.approx(net(11.0, 14.0))


def test_limit_down_close_postpones_sale():
    # 测试数据:第 1 天收盘封死跌停卖不掉,第 2 天尾盘才卖
    bars = pd.DataFrame([bar("A", 0, 11.0, up=True), bar("A", 1, 9.9, down=True), bar("A", 2, 9.5)])
    _, trades = theory.run(picks((0, "A", 1)), bars, D[:3])
    assert trades.iloc[0]["sell_date"] == D[2]
    assert trades.iloc[0]["ret"] == pytest.approx(net(11.0, 9.5))


def test_ex_dividend_uses_adjusted_prices():
    # 测试数据:第 1 天 10 送 10,因子翻倍,收盘 5.50 相当于除权前的 11.00,毛收益应为 0
    bars = pd.DataFrame([bar("A", 0, 11.0, up=True), bar("A", 1, 5.5, factor=2.0)])
    _, trades = theory.run(picks((0, "A", 1)), bars, D[:2])
    assert trades.iloc[0]["ret"] == pytest.approx(net(11.0, 11.0))


def test_max_positions():
    codes = list("ABCDEF")
    bars = pd.DataFrame([bar(c, d, 11.0, up=True) for c in codes for d in range(3)])
    daily, _ = theory.run(picks(*[(0, c, i + 1) for i, c in enumerate(codes)]), bars, D[:3])
    assert daily["n_pos"].max() == C.MAX_POSITIONS
