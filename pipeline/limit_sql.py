"""涨停、跌停、炸板、一字板、连板数的判定。全部用 SQL,价格先换算成"分"的整数再比较。

为什么用整数分:涨停价 = 前收盘 × 1.1 四舍五入到分。浮点数存不准 x.xx5,Python 的 round 又是银行家舍入,
两者都会在个别价格上差一分钱。换成整数后,四舍五入就是 (前收盘分 × 11 + 5) 整除 10,没有误差。

输入表需要的列:date, code, open, high, low, close, preclose(都是不复权价格,单位元)。
输出在输入的基础上增加:
  limit_c / down_c   涨停价、跌停价(分)
  is_limit_up        收盘价等于涨停价
  is_over_limit      收盘价高于涨停价:说明当天不受 10% 限制(新股上市初期、复牌首日等),不算涨停
  is_one_word        一字板:最低价等于涨停价,全天买不到
  is_broken          炸板:最高价摸到涨停价,但收盘没封住
  open_at_limit      开盘即涨停(模拟交易里记为买入失败)
  is_limit_down      收盘价等于或低于跌停价
  open_at_down       开盘即跌停(模拟交易里记为卖出失败)
  streak             连板数:到当天为止连续涨停的天数,未涨停为 0

连板按"这只股票自己的交易日"连续计算:停牌的日子在日线里没有行,所以停牌前后两个涨停算连续。
"""
from __future__ import annotations

import duckdb


def limit_up_cents(pre_cents: int) -> int:
    """涨停价(分)。与 SQL 里的公式一致,供单元测试和 Python 侧复用。"""
    return (pre_cents * 11 + 5) // 10


def limit_down_cents(pre_cents: int) -> int:
    return (pre_cents * 9 + 5) // 10


def build_flags(con: duckdb.DuckDBPyConnection, src: str, dst: str) -> None:
    con.execute(f"""
    create or replace table {dst} as
    with c as (
        select *,
               cast(round(open * 100) as bigint)     as open_c,
               cast(round(high * 100) as bigint)     as high_c,
               cast(round(low * 100) as bigint)      as low_c,
               cast(round(close * 100) as bigint)    as close_c,
               cast(round(preclose * 100) as bigint) as pre_c
        from {src}
    ), l as (
        select *,
               (pre_c * 11 + 5) // 10 as limit_c,
               (pre_c * 9 + 5) // 10  as down_c
        from c
    ), f as (
        select * exclude (open_c, high_c, low_c, close_c, pre_c),
               pre_c > 0 and close_c = limit_c                       as is_limit_up,
               pre_c > 0 and close_c > limit_c                       as is_over_limit,
               pre_c > 0 and close_c = limit_c and low_c = limit_c   as is_one_word,
               pre_c > 0 and high_c >= limit_c and close_c < limit_c as is_broken,
               pre_c > 0 and open_c >= limit_c                       as open_at_limit,
               pre_c > 0 and close_c <= down_c                       as is_limit_down,
               pre_c > 0 and open_c <= down_c                        as open_at_down
        from l
    ), g as (
        -- 经典的"岛屿"分组:同一段连续涨停的行,两个行号之差相同
        select *,
               row_number() over (partition by code order by date)
             - row_number() over (partition by code, is_limit_up order by date) as grp
        from f
    )
    select * exclude (grp),
           case when is_limit_up
                then row_number() over (partition by code, is_limit_up, grp order by date)
                else 0 end as streak
    from g
    """)
