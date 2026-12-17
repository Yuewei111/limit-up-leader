"""模拟账户规则的单元测试。

!!! 本文件里的所有行情都是手写的测试数据,不是真实行情,只在内存里使用,不得进入研究和网站。
"""
import pandas as pd
import pytest

from pipeline import config as C
from pipeline import sim

D = [pd.Timestamp(2000, 1, 3) + pd.Timedelta(days=i) for i in range(6)]


def bar(code, day, open_, close, up=False, open_lim=False, open_down=False, limit=None, factor=1.0, down=False):
    """测试数据:一行日线。"""
    return {"date": D[day], "code": code, "open": open_, "close": close, "hfq_factor": factor,
            "limit_c": int(round((limit or open_ * 1.1) * 100)), "is_limit_up": up,
            "open_at_limit": open_lim, "open_at_down": open_down, "is_limit_down": down}


def run(bars, picks, tiers=None, gate=True, rule="break_close"):
    p = pd.DataFrame([{"date": D[d], "code": c, "rank": r} for d, c, r in picks])
    return sim.run(p, pd.DataFrame(bars), D, tiers, use_gate=gate, sell_rule=rule)


def test_buy_day_cannot_sell_then_sell_at_next_close():
    # 测试数据:第 0 天出信号,第 1 天开盘 10 元买入;买入当天没封住但不能卖(T+1);
    # 第 2 天收盘 11 元仍没涨停 → 第 2 天尾盘卖出
    bars = [bar("A", 1, 10.0, 10.5), bar("A", 2, 10.8, 11.0), bar("A", 3, 11.0, 11.0)]
    daily, trades = run(bars, [(0, "A", 1)])
    assert trades[trades["status"] == "已卖出"].iloc[0]["sell_at"] == "尾盘"
    t = trades[trades["status"] == "已卖出"].iloc[0]
    buy_price = 10.0 * (1 + C.SLIPPAGE)
    shares = int(200_000 / (buy_price * (1 + C.COMMISSION)) // 100) * 100
    cost = shares * buy_price * (1 + C.COMMISSION)
    proceeds = shares * 11.0 * (1 - C.SLIPPAGE) * (1 - C.COMMISSION - C.STAMP_DUTY_OLD)
    assert t["buy_date"] == D[1] and t["sell_date"] == D[2]
    assert t["cost"] == pytest.approx(cost, abs=0.01)
    assert t["proceeds"] == pytest.approx(proceeds, abs=0.01)
    assert daily["equity"].iloc[-1] == pytest.approx(C.INITIAL_CASH - cost + proceeds, abs=0.01)


def test_hold_while_limit_up_then_sell_on_break_day():
    # 测试数据:买入后连续两天收盘涨停,第 3 天断板 → 第 3 天尾盘按收盘价 12.0 卖
    bars = [bar("A", 1, 10.0, 11.0, up=True), bar("A", 2, 11.5, 12.1, up=True),
            bar("A", 3, 12.5, 12.0), bar("A", 4, 11.0, 11.0)]
    _, trades = run(bars, [(0, "A", 1)])
    t = trades[trades["status"] == "已卖出"].iloc[0]
    assert t["sell_date"] == D[3] and t["sell_price"] == pytest.approx(12.0 * (1 - C.SLIPPAGE), abs=0.001)
    # 需求文档原规则:断板的下一个交易日开盘卖
    _, trades = run(bars, [(0, "A", 1)], rule="next_open")
    t = trades[trades["status"] == "已卖出"].iloc[0]
    assert t["sell_date"] == D[4] and t["sell_price"] == pytest.approx(11.0 * (1 - C.SLIPPAGE), abs=0.001)


def test_buy_day_fails_but_next_day_seals_keeps_holding():
    # 测试数据:买入当天没封住,第 2 天涨停 → 继续拿;第 3 天断板 → 第 3 天尾盘卖
    bars = [bar("A", 1, 10.0, 10.2), bar("A", 2, 10.3, 11.22, up=True), bar("A", 3, 11.5, 11.4), bar("A", 4, 11.0, 11.0)]
    _, trades = run(bars, [(0, "A", 1)])
    assert trades[trades["status"] == "已卖出"].iloc[0]["sell_date"] == D[3]


def test_buy_fails_when_open_at_limit_or_suspended():
    bars = [bar("A", 1, 11.0, 11.0, up=True, open_lim=True)]  # B 第 1 天没有行 = 停牌
    daily, trades = run(bars, [(0, "A", 1), (0, "B", 2)])
    assert set(trades["status"]) == {"买入失败"}
    assert dict(zip(trades["code"], trades["note"])) == {"A": "开盘即涨停", "B": "停牌"}
    assert daily["equity"].iloc[-1] == C.INITIAL_CASH


def test_sell_postponed_when_limit_down():
    # 测试数据:第 2 天封死跌停,卖不掉,顺延到第 3 天
    bars = [bar("A", 1, 10.0, 9.5), bar("A", 2, 8.55, 8.55, open_down=True, down=True), bar("A", 3, 8.0, 8.2)]
    _, trades = run(bars, [(0, "A", 1)])
    t = trades[trades["status"] == "已卖出"].iloc[0]
    assert t["sell_date"] == D[3] and "收盘跌停" in t["note"]
    _, trades = run(bars, [(0, "A", 1)], rule="next_open")
    t = trades[trades["status"] == "已卖出"].iloc[0]
    assert t["sell_date"] == D[3] and "开盘跌停" in t["note"]


def test_cold_sentiment_blocks_new_positions():
    bars = [bar("A", 1, 10.0, 10.5), bar("A", 2, 10.0, 10.0)]
    _, trades = run(bars, [(0, "A", 1)], tiers={D[0]: "冷"})
    assert trades.iloc[0]["note"] == "情绪为冷,不开新仓"
    _, trades = run(bars, [(0, "A", 1)], tiers={D[0]: "冷"}, gate=False)
    assert (trades["status"] == "已卖出").any()


def test_max_five_positions():
    codes = list("ABCDEF")
    bars = [bar(c, d, 10.0, 11.0, up=True) for c in codes for d in range(1, 6)]
    daily, trades = run(bars, [(0, c, i + 1) for i, c in enumerate(codes)])
    assert daily["n_pos"].max() == 5
    assert trades[trades["status"] == "买入失败"]["note"].tolist() == ["仓位已满"]


def test_position_settled_when_stock_stops_trading():
    # 测试数据:第 1 天买入,第 2 天涨停继续拿,之后这只股票再也没有行情(退市)。
    # 第 3 天应按最后一次估的市值结算,钱回到现金里,不能一直占着仓位。
    bars = [bar("A", 1, 10.0, 10.2), bar("A", 2, 10.5, 11.22, up=True)]
    daily, trades = run(bars, [(0, "A", 1)])
    t = trades[trades["status"] == "已卖出"].iloc[0]
    assert t["sell_at"] == "退市结算" and t["sell_date"] == D[3]
    buy_price = 10.0 * (1 + C.SLIPPAGE)
    shares = int(200_000 / (buy_price * (1 + C.COMMISSION)) // 100) * 100
    assert t["proceeds"] == pytest.approx(shares * 11.22, abs=0.01)
    assert daily["n_pos"].iloc[-1] == 0
    assert daily["cash"].iloc[-1] == pytest.approx(daily["equity"].iloc[-1])


def test_suspended_position_is_kept_not_settled():
    # 测试数据:第 3 天停牌(没有行情),第 4 天复牌并断板 → 停牌那天不动,第 4 天尾盘卖
    bars = [bar("A", 1, 10.0, 10.2), bar("A", 2, 10.5, 11.22, up=True), bar("A", 4, 11.0, 10.9)]
    daily, trades = run(bars, [(0, "A", 1)])
    t = trades[trades["status"] == "已卖出"].iloc[0]
    assert t["sell_at"] == "尾盘" and t["sell_date"] == D[4]
    assert daily["n_pos"].iloc[3] == 1
