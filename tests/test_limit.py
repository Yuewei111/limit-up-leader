"""涨停判定和连板数的单元测试。

!!! 本文件里的所有行情都是手写的测试数据,不是真实行情,只在内存数据库里使用,不得进入研究和网站。
"""
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

import duckdb
import pytest

from pipeline.limit_sql import build_flags, limit_down_cents, limit_up_cents


def exact_limit(pre: str) -> int:
    """用 Decimal 按定义算涨停价(分),作为对照答案。"""
    return int((Decimal(pre) * Decimal("1.1")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) * 100)


@pytest.mark.parametrize("pre,expected", [
    ("10.00", 1100),
    ("10.05", 1106),   # 11.055 → 11.06;Python round(11.055, 2) 会得到 11.05
    ("9.95", 1095),    # 10.945 → 10.95
    ("2.55", 281),     # 2.805 → 2.81
    ("1.23", 135),     # 1.353 → 1.35
    ("100.45", 11050), # 110.495 → 110.50
    ("0.95", 105),     # 1.045 → 1.05
])
def test_limit_up_price(pre, expected):
    cents = int(Decimal(pre) * 100)
    assert limit_up_cents(cents) == expected == exact_limit(pre)


def test_limit_up_matches_decimal_for_every_price():
    for cents in range(1, 300001):  # 0.01 元到 3000 元,逐分核对
        d = (Decimal(cents) * Decimal("1.1")).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        assert limit_up_cents(cents) == int(d)


def test_limit_down_price():
    assert limit_down_cents(1000) == 900
    assert limit_down_cents(1005) == 905   # 9.045 → 9.05
    assert limit_down_cents(995) == 896    # 8.955 → 8.96


def run(rows):
    """rows: (code, 第几天, open, high, low, close, preclose)。测试数据。"""
    con = duckdb.connect()
    con.execute("create table t(date date, code varchar, open double, high double, low double, close double, preclose double)")
    d0 = date(2000, 1, 3)
    con.executemany("insert into t values (?,?,?,?,?,?,?)",
                    [(d0 + timedelta(days=n), c, o, h, l, cl, p) for c, n, o, h, l, cl, p in rows])
    build_flags(con, "t", "out")
    cols = ["is_limit_up", "is_over_limit", "is_one_word", "is_broken", "open_at_limit",
            "is_limit_down", "open_at_down", "streak"]
    res = con.execute(f"select code, date, {', '.join(cols)} from out order by code, date").fetchall()
    return [dict(zip(["code", "date"] + cols, r)) for r in res]


def test_flags_single_day():
    r = run([
        ("UP",    0, 10.20, 11.06, 10.10, 11.06, 10.05),  # 普通涨停
        ("ONE",   0, 11.06, 11.06, 11.06, 11.06, 10.05),  # 一字板
        ("BRK",   0, 10.20, 11.06, 10.10, 10.90, 10.05),  # 摸到涨停没封住
        ("NEAR",  0, 10.20, 11.05, 10.10, 11.05, 10.05),  # 差一分,不算
        ("OVER",  0, 10.20, 13.00, 10.10, 13.00, 10.05),  # 超过涨停价:无涨跌幅限制的日子
        ("DOWN",  0,  9.05,  9.30,  9.05,  9.05, 10.05),  # 开盘即跌停并收在跌停
        ("TUP",   0, 11.06, 11.06, 10.50, 11.06, 10.05),  # 开盘涨停、盘中开过板、收盘封回(T 字板)
    ])
    by = {x["code"]: x for x in r}
    assert by["UP"]["is_limit_up"] and not by["UP"]["is_one_word"] and by["UP"]["streak"] == 1
    assert by["ONE"]["is_limit_up"] and by["ONE"]["is_one_word"] and by["ONE"]["open_at_limit"]
    assert by["BRK"]["is_broken"] and not by["BRK"]["is_limit_up"] and by["BRK"]["streak"] == 0
    assert not by["NEAR"]["is_limit_up"] and not by["NEAR"]["is_broken"]
    assert by["OVER"]["is_over_limit"] and not by["OVER"]["is_limit_up"] and by["OVER"]["streak"] == 0
    assert by["DOWN"]["is_limit_down"] and by["DOWN"]["open_at_down"]
    assert by["TUP"]["is_limit_up"] and by["TUP"]["open_at_limit"] and not by["TUP"]["is_one_word"]


def test_streak_counts_and_resets():
    # 测试数据:A 连续 3 板 → 断一天 → 再 2 板;B 穿插其中,互不影响
    def up(code, n, pre):
        lim = limit_up_cents(int(round(pre * 100))) / 100
        return (code, n, pre, lim, pre, lim, pre), lim

    rows, p = [], 10.00
    for n in range(3):
        row, p = up("A", n, p)
        rows.append(row)
    rows.append(("A", 3, p, p, p - 0.5, p - 0.3, p))  # 没涨停
    p = round(p - 0.3, 2)
    for n in (4, 5):
        row, p = up("A", n, p)
        rows.append(row)
    rows.append(("B", 0, 5.0, 5.1, 4.9, 5.0, 5.0))
    row, _ = up("B", 1, 5.0)
    rows.append(row)

    r = run(rows)
    assert [x["streak"] for x in r if x["code"] == "A"] == [1, 2, 3, 0, 1, 2]
    assert [x["streak"] for x in r if x["code"] == "B"] == [0, 1]


def test_streak_survives_suspension_gap():
    # 测试数据:停牌的日子在日线里没有行,停牌前后的两个涨停算连续
    lim1 = limit_up_cents(1000) / 100
    lim2 = limit_up_cents(int(round(lim1 * 100))) / 100
    r = run([
        ("S", 0, 10.0, lim1, 10.0, lim1, 10.0),
        ("S", 30, lim1, lim2, lim1, lim2, lim1),  # 中间 29 天没有行
    ])
    assert [x["streak"] for x in r] == [1, 2]
