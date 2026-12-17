"""底部放量模型账户的测试:盯市、资金顺序、成本、同一只不重复买。用的都是手工造的小例子(测试数据,不是真实行情)。"""
import numpy as np
import pandas as pd
import pytest

from pipeline.bottom_account import run_account, summarize

CAL = list(pd.bdate_range("2020-01-06", periods=6))


def marks(**cols):
    return pd.DataFrame(cols, index=CAL, dtype=float)


def trade(code, buy, sell, ret, base):
    return {"code": code, "buy_date": CAL[buy], "sell_date": CAL[sell], "ret": ret, "mark_id": code, "mark_base": base}


def test_marks_to_market_every_day():
    # 第 0 天按 10 元买入 2%,之后收盘价 10、9、11、12;第 3 天收盘卖,毛收益 +20%
    m = marks(A=[10, 9, 11, 12, 12, 12])
    out = run_account(pd.DataFrame([trade("A", 0, 3, 0.20, 10.0)]), CAL, m, stake=0.02, cost=0.0)
    c = out["curve"].to_numpy()
    assert c[0] == pytest.approx(1.0)               # 买入当天收盘价等于买入价
    assert c[1] == pytest.approx(1 - 0.02 * 0.1)    # 跌 10%,浮亏要算进净值
    assert c[2] == pytest.approx(1 + 0.02 * 0.1)
    assert c[3] == pytest.approx(1 + 0.02 * 0.2)    # 卖出后等于成交结果
    assert c[5] == pytest.approx(1 + 0.02 * 0.2)


def test_cost_charged_once_at_sale():
    m = marks(A=[10, 10, 10, 10, 10, 10])
    out = run_account(pd.DataFrame([trade("A", 0, 2, 0.0, 10.0)]), CAL, m, stake=0.5, cost=0.01)
    assert out["curve"].iloc[1] == pytest.approx(1.0)
    assert out["curve"].iloc[-1] == pytest.approx(1 - 0.5 * 0.01)


def test_sale_proceeds_not_usable_same_day():
    # A 用掉全部现金,第 2 天收盘卖出;B 第 2 天盘中要买。卖出的钱还没到,B 买不成。
    m = marks(A=[10, 10, 10, 10, 10, 10], B=[5, 5, 5, 5, 5, 5])
    t = pd.DataFrame([trade("A", 0, 2, 0.0, 10.0), trade("B", 2, 4, 0.0, 5.0)])
    out = run_account(t, CAL, m, stake=1.0, cost=0.0)
    assert list(out["taken"]) == [True, False]
    # 换成第 3 天买就可以
    t2 = pd.DataFrame([trade("A", 0, 2, 0.0, 10.0), trade("B", 3, 4, 0.0, 5.0)])
    assert list(run_account(t2, CAL, m, stake=1.0, cost=0.0)["taken"]) == [True, True]


def test_stake_uses_previous_close_equity():
    # 第 0 天买 A(20%),第 1 天 A 涨 20%,总资产 1.04;第 2 天买 B 应按 1.04 的 20% 下注
    m = marks(A=[10, 12, 12, 12, 12, 12], B=[5, 5, 5, 5, 5, 5])
    t = pd.DataFrame([trade("A", 0, 5, 0.2, 10.0), trade("B", 2, 5, 0.0, 5.0)])
    out = run_account(t, CAL, m, stake=0.2, cost=0.0)
    assert out["turnover"] == pytest.approx(0.2 + 0.2 * 1.04)


def test_same_stock_not_bought_twice_while_held():
    m = marks(A=[10, 10, 10, 10, 10, 10])
    t = pd.DataFrame([trade("A", 0, 4, 0.0, 10.0), trade("A", 1, 5, 0.0, 10.0)])
    assert list(run_account(t, CAL, m, stake=0.1, cost=0.0)["taken"]) == [True, False]


def test_suspended_days_carry_last_price():
    m = marks(A=[10, 11, np.nan, np.nan, 12, 12])
    out = run_account(pd.DataFrame([trade("A", 0, 4, 0.2, 10.0)]), CAL, m, stake=0.1, cost=0.0)
    assert out["curve"].iloc[2] == pytest.approx(1 + 0.1 * 0.1)   # 停牌日沿用 11 元


def test_unknown_mark_column_raises():
    with pytest.raises(KeyError):
        run_account(pd.DataFrame([trade("Z", 0, 1, 0.0, 1.0)]), CAL, marks(A=[1] * 6))


def test_summarize_drawdown_and_years():
    c = pd.Series([1.0, 1.1, 0.99, 1.2], index=pd.to_datetime(["2020-12-30", "2020-12-31", "2021-01-04", "2021-01-05"]))
    s = summarize(c)
    assert s["dd"] == pytest.approx(-10.0)
    assert s["cum"] == pytest.approx(20.0)
    assert s["years"] == {"2020": 10.0, "2021": 9.1}


def test_cost_can_differ_per_trade():
    m = marks(A=[10] * 6, B=[5] * 6)
    t = pd.DataFrame([trade("A", 0, 2, 0.0, 10.0), trade("B", 0, 2, 0.0, 5.0)])
    out = run_account(t, CAL, m, stake=0.5, cost=np.array([0.01, 0.02]))
    assert out["curve"].iloc[-1] == pytest.approx(1 - 0.5 * 0.01 - 0.5 * 0.02)
