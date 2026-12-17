"""第 2 步:算出三层指标和次日标签,写入数据库。

生成的表(都带 _all 后缀,含回测期;研究代码一律通过 pipeline.db.connect() 读过滤后的视图):
  industry_hist   申万行业分类的历史变动
  market_all      每天一行:市场情绪层的原始指标(只统计主板、上市满一年的股票)
  sector_all      每天每个行业一行:板块层指标
  features_all    每天每只"符合范围的涨停股"一行:个股指标 + 当天的市场/板块指标 + 次日标签

这里只做机械的计算,不看任何指标和标签之间的关系,所以对全部日期一起算是安全的:
每个指标只用到当天及以前的数据;标签(n1_ 和 n2_ 开头的列)用到之后一两天的数据,只能当答案,不能当指标。

用法: python -m pipeline.features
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

    con.execute(f"""
    create or replace table industry_hist as
    select symbol as code, cast(start_date as date) as start_date, industry_code
    from read_csv('{(DATA / "industry_sw_hist.csv").as_posix()}', all_varchar = true)
    where start_date is not null and industry_code is not null
    """)

    # 交易日历:库里出现过的日期
    con.execute("""
    create or replace temp table cal as
    select date, lead(date) over (order by date) as next_date, lag(date) over (order by date) as prev_date,
           lead(date, 2) over (order by date) as next2_date
    from (select distinct date from bars_all)
    """)

    # 每行补上行业、复权价、流通市值
    con.execute("""
    create or replace temp table b as
    select x.date, x.code, x.open, x.high, x.low, x.close, x.preclose, x.volume, x.amount, x.turnover,
           x.is_limit_up, x.is_one_word, x.is_broken, x.open_at_limit, x.is_limit_down, x.open_at_down,
           x.streak, x.eligible, x.limit_c, coalesce(x.hfq_factor, 1) as factor,
           substr(i.industry_code, 1, 2) as l1, substr(i.industry_code, 1, 4) as l2,
           x.close * coalesce(x.hfq_factor, 1) as adj_close,
           x.open * coalesce(x.hfq_factor, 1) as adj_open,
           -- 换手率 = 成交股数 ÷ 流通股数,反推流通股数,再乘收盘价得流通市值(元);成交量单位是手
           case when x.turnover > 0 then x.close * x.volume * 100 / (x.turnover / 100) end as float_mv
    from bars_all x asof left join industry_hist i on x.code = i.code and x.date >= i.start_date
    """)

    # 逐只股票的时间窗口指标,以及之后一两天的情况(标签)
    con.execute("""
    create or replace temp table w as
    select *,
           close / preclose - 1 as ret1,
           adj_close / lag(adj_close, 5) over win - 1  as ret5,
           adj_close / lag(adj_close, 10) over win - 1 as ret10,
           adj_close / lag(adj_close, 20) over win - 1 as ret20,
           adj_close / lag(adj_close, 60) over win - 1 as ret60,
           amount / nullif(avg(amount) over (win rows between 5 preceding and 1 preceding), 0) as amt_ratio,
           turnover / nullif(avg(turnover) over (win rows between 5 preceding and 1 preceding), 0) as turn_ratio,
           sum(cast(is_limit_up as int)) over (win rows between 20 preceding and 1 preceding) as ups20,
           sum(cast(is_broken as int)) over (win rows between 20 preceding and 1 preceding) as brokens20,
           (high - low) / preclose as amplitude,
           -- 形态类
           open / preclose - 1 as gap_open,                       -- 当天开盘涨幅
           low / preclose - 1 as low_ret,                         -- 当天最低点相对前收盘(是否翻绿过)
           adj_close / max(adj_close) over (win rows between 249 preceding and current row) as pos250,  -- 离一年高点多远(1 = 新高)
           adj_close / max(adj_close) over (win rows between 59 preceding and current row) as pos60,
           sum(cast(is_limit_up as int)) over (win rows between 10 preceding and 1 preceding) as ups10,
           sum(cast(is_limit_up as int)) over (win rows between 250 preceding and 1 preceding) as ups250, -- 股性:一年内涨停过几次
           max(streak) over (win rows between 20 preceding and 1 preceding) as peak20,                    -- 近 20 天到过的最高板
           turnover / nullif(lag(turnover) over win, 0) as turn_vs_prev,                                  -- 换手率比昨天(缩量加速还是放量分歧)
           lag(streak) over win as prev_streak,
           lag(date) over win as prev_bar_date,
           lag(is_limit_up) over win as prev_up,
           lag(eligible) over win as prev_eligible,
           lead(date) over win as n1_date,
           lead(is_limit_up) over win as n1_up,
           lead(open_at_limit) over win as n1_open_at_limit,
           lead(open_at_down) over win as n1_open_at_down,
           lead(adj_open) over win as n1_adj_open,
           lead(adj_close) over win as n1_adj_close,
           lead(open) over win / close - 1 as n1_open_gap_raw,
           -- 次日盘中摸到涨停价的情况(用来模拟"涨停价排队买入")
           lead(cast(round(high * 100) as bigint) >= limit_c) over win as n1_touch,        -- 最高价到过涨停价
           lead(cast(round(low * 100) as bigint) < limit_c) over win as n1_below_limit,    -- 全天有过低于涨停价的成交(不是一字)
           lead(is_broken) over win as n1_broken,
           lead(limit_c / 100.0 * factor) over win as n1_adj_limit,
           lead(date, 2) over win as n2_date,
           lead(adj_open, 2) over win as n2_adj_open
    from b
    window win as (partition by code order by date)
    """)
    con.execute("drop table b")

    # "连板不破就一直拿"的每笔收益:次日开盘买入;之后第一个收盘没涨停的日子记为断板日,
    # 断板日的下一个交易日开盘卖出;如果那天开盘即跌停就顺延。和 pipeline/sim.py 的规则一致。
    con.execute("""
    create or replace temp table path as
    with r as (
        select code, date, adj_open, adj_close, is_limit_up, is_limit_down, open_at_down,
               row_number() over (partition by code order by date) as rn
        from w
    ), r2 as (
        select *,
               -- 尾盘卖的规则:买入日之后第一个"收盘没涨停、也没封死跌停"的行,当天收盘卖
               min(case when not is_limit_up and not is_limit_down then rn end) over (partition by code order by rn
                   rows between 1 following and unbounded following) as close_sell_rn,
               -- 从这一行起(含)第一个没涨停的行
               min(case when not is_limit_up then rn end) over (partition by code order by rn
                   rows between current row and unbounded following) as brk_rn,
               -- 这一行之后第一个"开盘没跌停"的行(卖得出去的那天)
               min(case when not open_at_down then rn end) over (partition by code order by rn
                   rows between 1 following and unbounded following) as sell_rn
        from r
    )
    select s.code, s.date as signal_date,
           e.date as buy_date, b.date as break_date, x.date as hold_sell_date,
           x.adj_open / e.adj_open - 1 as ret_hold,
           b.rn - e.rn as boards_held,          -- 买入后又吃到几个涨停(买入当天封住算 1 个)
           x.rn - e.rn as hold_days,
           cs.date as hold_close_date,
           cs.adj_close / e.adj_open - 1 as ret_hold_close   -- 断板当天尾盘卖(买入当天不能卖)
    from r2 s
    join r2 e on e.code = s.code and e.rn = s.rn + 1
    left join r2 b on b.code = e.code and b.rn = e.brk_rn
    left join r2 x on x.code = b.code and x.rn = b.sell_rn
    left join r2 cs on cs.code = e.code and cs.rn = e.close_sell_rn
    where s.is_limit_up
    """)

    # 市场情绪层:每天一行
    con.execute("""
    create or replace table market_all as
    select w.date,
           count(*) as n_stocks,
           count(*) filter (where is_limit_up) as n_up,
           count(*) filter (where is_limit_down) as n_down,
           count(*) filter (where is_broken) as n_broken,
           count(*) filter (where is_limit_up and streak >= 2) as n_streak2,
           count(*) filter (where is_limit_up and is_one_word) as n_one_word,
           max(streak) as max_streak,
           avg(ret1) as mkt_ret,
           avg(cast(ret1 > 0 as int)) as adv_ratio,
           -- 昨天涨停的股票(昨天也要符合范围,且昨天确实是上一个交易日)今天的表现
           count(*) filter (where prev_up and prev_eligible and prev_bar_date = c.prev_date) as n_prev_up,
           avg(ret1) filter (where prev_up and prev_eligible and prev_bar_date = c.prev_date) as prev_up_ret,
           avg(cast(is_limit_up as int)) filter (where prev_up and prev_eligible and prev_bar_date = c.prev_date) as prev_up_cont
    from w join cal c using (date)
    where eligible
    group by w.date
    order by w.date
    """)
    con.execute("""
    alter table market_all add column broken_ratio double;
    update market_all set broken_ratio = n_broken / nullif(n_up + n_broken, 0);
    """)
    # 高位亏钱效应:昨天的最高板(可能不止一只)今天怎么样;以及涨停家数、最高板相对前几天的变化
    con.execute("""
    create or replace temp table topprev as
    select w.date, avg(w.ret1) as top_prev_ret, avg(cast(w.is_limit_up as int)) as top_prev_cont
    from w join cal c using (date) join market_all pm on pm.date = c.prev_date
    where w.prev_bar_date = c.prev_date and w.prev_up and w.prev_eligible and w.prev_streak = pm.max_streak
    group by w.date
    """)
    con.execute("""
    create or replace table market_all as
    select m.*, t.top_prev_ret, t.top_prev_cont,
           m.n_up / nullif(avg(m.n_up) over (order by m.date rows between 5 preceding and 1 preceding), 0) as n_up_ratio5,
           m.max_streak - lag(m.max_streak) over (order by m.date) as max_streak_chg,
           avg(m.prev_up_ret) over (order by m.date rows between 2 preceding and current row) as prev_up_ret_ma3
    from market_all m left join topprev t using (date)
    order by m.date
    """)
    # 身位:每天每个连板高度有几只、上面还压着几只、这个高度今天的晋级率
    con.execute("""
    create or replace temp table tier as
    with t as (
        select date, streak, count(*) as n_tier from w where eligible and is_limit_up group by date, streak
    )
    select t.date, t.streak, t.n_tier,
           coalesce(sum(t.n_tier) over (partition by t.date order by t.streak desc
                                        rows between unbounded preceding and 1 preceding), 0) as n_higher,
           -- 晋级率:昨天 N-1 板的股票里,今天有多大比例晋级成 N 板(只对 2 板及以上有意义)
           case when t.streak >= 2 then t.n_tier * 1.0 / p.n_tier end as promo_rate
    from t join cal c using (date)
    left join t p on p.date = c.prev_date and p.streak = t.streak - 1
    """)

    # 板块层:每天每个申万一级行业一行
    con.execute("""
    create or replace table sector_all as
    with s as (
        select date, l1,
               count(*) as sec_n,
               count(*) filter (where is_limit_up) as sec_n_up,
               count(*) filter (where is_limit_up and streak >= 2) as sec_n_streak2,
               max(streak) as sec_max_streak,
               avg(ret1) as sec_ret1, avg(ret5) as sec_ret5, avg(ret20) as sec_ret20
        from w where eligible and l1 is not null
        group by date, l1
    )
    select *,
           sec_n_up * 1.0 / sec_n as sec_up_share,
           rank() over (partition by date order by sec_n_up desc) as sec_up_rank,
           rank() over (partition by date order by sec_ret5 desc) as sec_ret5_rank,
           count(*) over (partition by date) as n_sectors,
           -- 板块接力:昨天几只涨停、比昨天多了几只、近 5 天有几天涨停 ≥ 3 只、板块龙头今天有没有再晋级
           lag(sec_n_up) over sw as sec_n_up_prev,
           sec_n_up - lag(sec_n_up) over sw as sec_n_up_chg,
           sum(cast(sec_n_up >= 3 as int)) over (sw rows between 4 preceding and current row) as sec_up_days5,
           lag(sec_max_streak) over sw as sec_max_streak_prev,
           lag(sec_max_streak) over sw >= 2 and sec_max_streak = lag(sec_max_streak) over sw + 1 as sec_leader_adv
    from s
    window sw as (partition by l1 order by date)
    order by date, l1
    """)

    con.execute("""
    create or replace temp table l2c as
    select date, l2, count(*) filter (where is_limit_up) as l2_n_up, max(streak) as l2_max_streak
    from w where eligible and l2 is not null group by date, l2
    """)

    # 个股层:每天每只符合范围的涨停股一行
    con.execute("""
    create or replace table features_all as
    select w.date, w.code, w.l1, w.l2,
           w.close, w.streak, w.is_one_word, w.open_at_limit,
           w.turnover, w.turn_ratio, w.float_mv, w.amount, w.amt_ratio, w.amplitude,
           w.ret5, w.ret10, w.ret20, w.ret60, w.ups20, w.brokens20,
           w.streak = m.max_streak as is_mkt_top,
           w.streak = s.sec_max_streak as is_sec_top,
           rank() over (partition by w.date, w.l1 order by w.streak desc, w.amount desc) as sec_rank,
           s.sec_n, s.sec_n_up, s.sec_n_streak2, s.sec_up_share, s.sec_up_rank, s.sec_ret1, s.sec_ret5, s.sec_ret20,
           s.sec_ret5_rank, l.l2_n_up,
           m.n_up, m.n_down, m.n_broken, m.broken_ratio, m.n_streak2, m.max_streak, m.mkt_ret, m.adv_ratio,
           m.prev_up_ret, m.prev_up_cont,
           -- 形态
           w.gap_open, w.low_ret, w.pos250, w.pos60, w.ups250, w.peak20, w.turn_vs_prev,
           w.ups10 - least(w.streak - 1, 10) as ups10_other,           -- 近 10 天里不属于这一波连板的涨停次数(反包)
           w.streak = 1 and w.ups10 > 0 as is_rebound,                 -- 断板后再涨停
           -- 身位
           t.n_tier, t.n_higher, t.promo_rate,
           m.max_streak - w.streak as gap_to_top,
           t.n_tier = 1 and w.streak >= 2 as is_sole_tier,             -- 这个高度只有它一只(独苗)
           -- 卡位(日线近似):同一高度里谁封得更死。振幅越小排名越靠前,0 = 最强
           percent_rank() over (partition by w.date, w.streak order by w.amplitude, w.turnover) as seal_rank_tier,
           percent_rank() over (partition by w.date order by w.amplitude, w.turnover) as seal_rank_mkt,
           -- 板块接力
           s.sec_max_streak, s.sec_max_streak - w.streak as gap_to_sec_top,
           count(*) over (partition by w.date, w.l1, w.streak) as sec_n_same,
           s.sec_n_up_prev, s.sec_n_up_chg, s.sec_up_days5, s.sec_leader_adv,
           s.sec_max_streak >= 3 and w.streak <= 2 as is_follower,     -- 板块里有 3 板以上的龙头,自己是低位跟风
           l.l2_max_streak, w.streak = l.l2_max_streak as is_l2_top,
           -- 高位亏钱效应与节奏
           m.top_prev_ret, m.top_prev_cont, m.n_up_ratio5, m.max_streak_chg, m.prev_up_ret_ma3,
           -- ===== 以下是答案,不是指标 =====
           c.next_date,
           w.n1_date = c.next_date as n1_traded,
           case when w.n1_date = c.next_date then w.n1_up end as hit,
           w.n1_open_at_limit, w.n1_open_gap_raw,
           w.n1_adj_close / w.n1_adj_open - 1 as n1_ret_open_close,
           w.n2_date,
           w.n2_adj_open / w.n1_adj_open - 1 as ret_open_open,
           -- 持有口径:次日开盘买,连板不破一直拿,断板的下一个交易日开盘卖
           p.ret_hold, p.boards_held, p.hold_days, p.break_date, p.hold_sell_date,
           p.ret_hold_close, p.hold_close_date,
           -- 打板口径:次日在涨停价买入(摸到涨停价且不是一字才算买得到),再下一日开盘卖
           w.n1_touch, w.n1_broken,
           w.n1_touch and w.n1_below_limit as n1_board_fill,
           w.n2_adj_open / w.n1_adj_limit - 1 as ret_board_open,
           w.n1_adj_close / w.n1_adj_limit - 1 as n1_ret_board_close
    from w
    join cal c using (date)
    join market_all m using (date)
    left join path p on p.code = w.code and p.signal_date = w.date
    left join tier t on t.date = w.date and t.streak = w.streak
    left join sector_all s on s.date = w.date and s.l1 = w.l1
    left join l2c l on l.date = w.date and l.l2 = w.l2
    where w.is_limit_up and w.eligible
    order by w.date, w.code
    """)

    print(con.sql("""
        select count(*) as 涨停样本, count(distinct date) as 交易日, min(date) as 起, max(date) as 止,
               count(*) filter (where l1 is null) as 无行业, count(*) filter (where float_mv is null) as 无流通市值,
               count(*) filter (where ret60 is null) as 无60日涨幅, count(*) filter (where hit is null) as 无次日结果
        from features_all
    """).df().T.to_string(header=False))
    print(con.sql("select count(*) as 市场表行数, count(*) filter (where prev_up_ret is null) as 无昨日涨停收益 from market_all").df().T.to_string(header=False))
    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
