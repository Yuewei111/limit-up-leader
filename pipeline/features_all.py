"""给"全部符合范围的股票"每天算一行指标和次日结果(不只是涨停股),写入 candidates_all 表。

用途:第 2 步第六轮——预测"明天谁会涨停",在它涨停之前买。
和 features.py 的区别:那边只有当天已经涨停的股票;这里是全部股票,约 500 万行。

研究代码通过 pipeline.db.connect() 读 candidates 视图(已挡掉回测期)。
用法: python -m pipeline.features_all(要先跑过 pipeline.features,需要它生成的 market_all、sector_all)
"""
from __future__ import annotations

import sys

import duckdb

from pipeline.config import DATA, DB_PATH


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    con = duckdb.connect(str(DB_PATH))
    con.execute(f"set threads = 2; set memory_limit = '2500MB'; set temp_directory = '{(DATA / 'duck_tmp').as_posix()}'")
    con.execute("set preserve_insertion_order = false")

    con.execute("""
    create or replace temp table cal as
    select date, lead(date) over (order by date) as next_date from (select distinct date from bars_all)
    """)
    con.execute("""
    create or replace temp table b as
    select x.date, x.code, x.open, x.high, x.low, x.close, x.preclose, x.amount, x.turnover,
           x.is_limit_up, x.is_broken, x.open_at_limit, x.open_at_down, x.streak, x.eligible,
           substr(i.industry_code, 1, 2) as l1,
           x.close * coalesce(x.hfq_factor, 1) as adj_close,
           x.open * coalesce(x.hfq_factor, 1) as adj_open,
           case when x.turnover > 0 then x.close * x.volume * 100 / (x.turnover / 100) end as float_mv
    from bars_all x asof left join industry_hist i on x.code = i.code and x.date >= i.start_date
    """)
    con.execute("""
    create or replace temp table w as
    select *,
           row_number() over win as rn,
           close / preclose - 1 as ret1,
           high / preclose - 1 as high_ret,
           open / preclose - 1 as gap_open,
           (high - low) / preclose as amplitude,
           case when high > low then (close - low) / (high - low) end as close_pos,   -- 收在当天的什么位置(1 = 最高点)
           adj_close / lag(adj_close, 3) over win - 1  as ret3,
           adj_close / lag(adj_close, 5) over win - 1  as ret5,
           adj_close / lag(adj_close, 20) over win - 1 as ret20,
           adj_close / lag(adj_close, 60) over win - 1 as ret60,
           adj_close / max(adj_close) over (win rows between 59 preceding and current row) as pos60,
           adj_close / max(adj_close) over (win rows between 249 preceding and current row) as pos250,
           amount / nullif(avg(amount) over (win rows between 5 preceding and 1 preceding), 0) as amt_ratio,
           turnover / nullif(avg(turnover) over (win rows between 5 preceding and 1 preceding), 0) as turn_ratio,
           stddev_samp(close / preclose - 1) over (win rows between 20 preceding and 1 preceding) as vol20,
           sum(cast(is_limit_up as int)) over (win rows between 5 preceding and 1 preceding) as ups5,
           sum(cast(is_limit_up as int)) over (win rows between 20 preceding and 1 preceding) as ups20,
           sum(cast(is_limit_up as int)) over (win rows between 250 preceding and 1 preceding) as ups250,
           sum(cast(is_broken as int)) over (win rows between 20 preceding and 1 preceding) as brokens20,
           max(streak) over (win rows between 20 preceding and 1 preceding) as peak20,
           -- 之后的情况(答案)
           lead(date) over win as n1_date,
           lead(is_limit_up) over win as n1_up,
           lead(open_at_limit) over win as n1_open_at_limit,
           lead(open) over win / close - 1 as n1_open_gap,
           lead(adj_open) over win as n1_adj_open,
           lead(adj_close) over win as n1_adj_close,
           lead(adj_open, 2) over win as n2_adj_open,
           lead(date, 2) over win as n2_date
    from b
    window win as (partition by code order by date)
    """)
    con.execute("drop table b")

    # 持有口径:次日开盘买,连板不破一直拿,断板的下一个交易日开盘卖(开盘跌停顺延)
    con.execute("""
    create or replace temp table r2 as
    select code, date, rn, adj_open,
           min(case when not is_limit_up then rn end) over (partition by code order by rn
               rows between current row and unbounded following) as brk_rn,
           min(case when not open_at_down then rn end) over (partition by code order by rn
               rows between 1 following and unbounded following) as sell_rn
    from w
    """)
    con.execute("""
    create or replace temp table path as
    select e.code, e.rn - 1 as signal_rn, x.date as hold_sell_date,
           x.adj_open / e.adj_open - 1 as ret_hold, b.rn - e.rn as boards_held
    from r2 e
    join r2 b on b.code = e.code and b.rn = e.brk_rn
    join r2 x on x.code = b.code and x.rn = b.sell_rn
    """)
    con.execute("drop table r2")

    con.execute("""
    create or replace table candidates_all as
    select w.date, w.code, w.l1, w.close, w.amount,
           w.is_limit_up, w.is_broken, w.streak,
           w.ret1, w.high_ret, w.gap_open, w.amplitude, w.close_pos, w.ret3, w.ret5, w.ret20, w.ret60,
           w.pos60, w.pos250, w.amt_ratio, w.turn_ratio, w.turnover, w.float_mv, w.vol20,
           w.ups5, w.ups20, w.ups250, w.brokens20, w.peak20,
           s.sec_n_up, s.sec_up_share, s.sec_ret1, s.sec_ret5, s.sec_ret20, s.sec_max_streak, s.sec_up_days5,
           s.sec_n_up_chg, cast(s.sec_leader_adv as int) as sec_leader_adv,
           w.ret1 - s.sec_ret1 as ret1_vs_sec,
           m.n_up, m.n_down, m.max_streak, m.prev_up_cont, m.prev_up_ret, m.mkt_ret, m.broken_ratio, m.n_streak2,
           -- ===== 以下是答案 =====
           c.next_date,
           w.n1_date = c.next_date as n1_traded,
           case when w.n1_date = c.next_date then w.n1_up end as hit,
           w.n1_open_at_limit, w.n1_open_gap,
           w.n1_adj_close / w.n1_adj_open - 1 as n1_ret_open_close,
           w.n2_date, w.n2_adj_open / w.n1_adj_open - 1 as ret_open_open,
           p.ret_hold, p.boards_held, p.hold_sell_date
    from w
    join cal c using (date)
    join market_all m using (date)
    left join sector_all s on s.date = w.date and s.l1 = w.l1
    left join path p on p.code = w.code and p.signal_rn = w.rn
    where w.eligible and w.date >= date '2015-07-01'
    """)
    print(con.sql("""
        select count(*) as 行数, count(distinct date) as 交易日, count(*) filter (where hit) as 次日涨停,
               round(avg(cast(hit as int)) * 100, 3) as 次日涨停比例,
               count(*) filter (where ret_hold is null) as 无持有收益
        from candidates_all
    """).df().T.to_string(header=False))
    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
