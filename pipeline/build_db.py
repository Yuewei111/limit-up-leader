"""把逐只落盘的日线合并入 DuckDB,并算出涨停相关的标记。

表(都带 _all 后缀,表示含回测期数据;研究代码不要直接读它们,用 pipeline.db.connect()):
  stocks        股票基本信息(baostock):代码、名称、上市日、退市日
  bars_all      日线 + 涨停标记 + 连板数 + 是否纳入评分范围(eligible)

日线来源:东方财富(data/daily_em)。前收盘 = 收盘 − 涨跌额,除权除息日用新浪复权因子修正。
ST 标记:baostock 日线下完后由 merge_baostock 补上;在那之前 is_st 为 NULL。

用法: python -m pipeline.build_db
"""
from __future__ import annotations

import sys

import duckdb

from pipeline.config import DATA, DB_PATH, MIN_LISTED_DAYS, MIN_PRICE, POST_ST_EXCLUDE_DAYS
from pipeline.limit_sql import build_flags


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    con = duckdb.connect(str(DB_PATH))
    con.execute(f"set threads = 2; set memory_limit = '1400MB'; set temp_directory = '{(DATA / 'duck_tmp').as_posix()}'")
    con.execute("set preserve_insertion_order = false")

    con.execute(f"""
    create or replace table stocks as
    select split_part(code, '.', 2) as code, code as bs_code, code_name as name,
           cast(ipoDate as date) as ipo_date,
           cast(nullif(outDate, '') as date) as out_date
    from read_csv('{(DATA / "stock_basic.csv").as_posix()}', all_varchar = true)
    where type = '1' and regexp_matches(code, '^(sh\\.60|sz\\.00)')
    """)

    # 复权因子(新浪):只在除权除息日变化。没有因子文件的股票视为从未除权。
    con.execute(f"""
    create or replace table factors as
    select code, cast(date as date) as date, hfq_factor
    from read_parquet('{(DATA / "factor_sina").as_posix()}/*.parquet')
    """)

    # 配股一览(东财):用来识别深市配股复牌日。
    # 深市配股的除权参考价按"实际认购比例"算:(停牌前收盘价 + 配股价 × 实际比例) ÷ (1 + 实际比例),
    # 新浪的复权因子用的是名义比例(如 10 配 3),两者差几分钱,所以深市配股日不用因子、单独算。
    con.execute(f"""
    create or replace table rights as
    select 股票代码 as code, cast(股权登记日 as date) as record_date, cast(缴款截止日期 as date) as pay_end,
           cast(配股价 as double) as price,
           cast(配股数量 as double) / nullif(cast(配股前总股本 as double), 0) as ratio
    from read_csv('{(DATA / "rights_issue_em.csv").as_posix()}', all_varchar = true)
    where 股权登记日 is not null and 缴款截止日期 is not null
    """)

    # baostock 日线:自带交易所口径的前收盘价和 ST 标记。有它的行以它为准,没有的行用上面自己推算的。
    bs_files = list((DATA / "daily_raw").glob("*.parquet"))
    if bs_files:
        con.execute(f"""
        create or replace temp table bs as
        select cast(date as date) as date, split_part(code, '.', 2) as code,
               case when tradestatus = '1' and preclose > 0 then preclose end as bs_preclose,
               isST = '1' as bs_st
        from read_parquet('{(DATA / "daily_raw").as_posix()}/*.parquet')
        """)
    else:
        con.execute("create or replace temp table bs (date date, code varchar, bs_preclose double, bs_st boolean)")
    print(f"baostock 日线文件 {len(bs_files)} 个")

    # 前收盘:平时 = 上一个交易日的原始收盘价;
    # 除权除息日 = 前一天收盘 × 前一天因子 ÷ 当天因子(交易所的除权除息参考价)。
    con.execute(f"""
    create or replace temp table lagged as
    with raw as (
        select 日期 as date, 股票代码 as code, 开盘 as open, 最高 as high, 最低 as low, 收盘 as close,
               round(收盘 - 涨跌额, 2) as preclose_raw,
               成交量 as volume, 成交额 as amount, 换手率 as turnover, 涨跌幅 as pct_chg
        from read_parquet('{(DATA / "daily_em").as_posix()}/*.parquet')
    ), withf as (
        select r.*, f.hfq_factor
        from raw r asof left join factors f on r.code = f.code and r.date >= f.date
    ), lagged as (
        -- 前一天的原始收盘价直接取上一行的收盘价(停牌的日子没有行,上一行就是停牌前最后一天)。
        -- 不用"收盘 − 涨跌额":东财的涨跌额在除权日有时已扣除权、有时没扣,口径不统一。
        -- 只有每只股票的第一行(没有上一行)才退回用涨跌额。
        select * exclude (preclose_raw),
               preclose_raw as preclose_em,
               coalesce(lag(close) over (partition by code order by date), preclose_raw) as preclose_raw,
               lag(hfq_factor) over (partition by code order by date) as prev_factor
        from withf
    )
    select *, prev_factor is not null and hfq_factor is not null
                  and abs(hfq_factor / prev_factor - 1) > 1e-9 as factor_changed
    from lagged
    """)
    # 深市配股复牌日(只有几十行):取这次配股的配股价和实际认购比例
    con.execute("""
    create or replace temp table rts as
    select l.code, l.date, first(r.price) as r_price, first(r.ratio) as r_ratio
    from lagged l join rights r on r.code = l.code and l.date > r.record_date and l.date <= r.pay_end + interval 15 day
    where l.factor_changed and l.code like '00%' and r.price is not null and r.ratio is not null
    group by l.code, l.date
    """)
    con.execute("""
    create or replace temp table src as
    with adj as (
        select l.*,
               case when t.r_price is not null
                    then round((l.preclose_raw + t.r_price * t.r_ratio) / (1 + t.r_ratio) + 1e-6, 2)
                    -- 加 1e-6 再四舍五入:参考价经常正好落在半分上(如 9.935),
                    -- 浮点误差会让它变成 9.93499… 而被舍掉;实测加这个量后与 baostock 的差异从 350 行降到 45 行
                    else round(l.preclose_raw * l.prev_factor / l.hfq_factor + 1e-6, 2) end as pre_adj
        from lagged l left join rts t on t.code = l.code and t.date = l.date
    ), checked as (
        select *,
               -- 保险:如果按修正后的参考价,当天价格跑出了涨跌停范围,而按原始收盘价没有,
               -- 说明这次因子变化并没有被交易所当作除权处理(少数重组、股改的情形),不修正
               factor_changed and not (
                   (cast(round(high * 100) as bigint) > (cast(round(pre_adj * 100) as bigint) * 11 + 5) // 10
                    or cast(round(low * 100) as bigint) < (cast(round(pre_adj * 100) as bigint) * 9 + 5) // 10)
                   and cast(round(high * 100) as bigint) <= (cast(round(preclose_raw * 100) as bigint) * 11 + 5) // 10
                   and cast(round(low * 100) as bigint) >= (cast(round(preclose_raw * 100) as bigint) * 9 + 5) // 10
               ) as is_ex_date
        from adj
    )
    , derived as (
        select * exclude (prev_factor, factor_changed, pre_adj),
               case when is_ex_date then pre_adj else preclose_raw end as preclose_derived
        from checked
    )
    select d.*,
           coalesce(bs.bs_preclose, d.preclose_derived) as preclose,
           case when bs.bs_preclose is not null then 'baostock' else 'derived' end as preclose_src,
           bs.bs_st as is_st
    from derived d left join bs on bs.code = d.code and bs.date = d.date
    """)
    build_flags(con, "src", "flagged")

    # 2026-11-17 审查后修改:原来用"退市日期往前 60 天不纳入",退市日期是事后才知道的,属于未来信息。
    # 现在只用当天就看得到的两条来代替:
    #   1. 最近 POST_ST_EXCLUDE_DAYS 个交易日内戴过 ST 帽子的不纳入。退市整理期的股票简称改成"XX退",
    #      数据里不再标 ST,但它此前一直是 ST,这一条能把它挡住;代价是正常摘帽的股票也要等这么多天。
    #   2. 收盘价低于 MIN_PRICE 元的不纳入。连续 20 个交易日收盘价低于 1 元会被强制退市。
    con.execute(f"""
    create or replace table bars_all as
    with f0 as (
        select *, row_number() over (partition by code order by date) as rn from flagged
    ), f as (
        -- last_st_rn:到当天为止,最近一次标 ST 是这只股票的第几个交易日
        select *, max(case when coalesce(is_st, false) then rn end) over (partition by code order by date) as last_st_rn from f0
    )
    select f.* exclude (rn, last_st_rn),
           s.ipo_date,
           -- 纳入评分范围:上市满一年、不是 ST、近期没戴过 ST 帽子、股价不低于 1 元
           s.ipo_date is not null and f.date >= s.ipo_date + interval {MIN_LISTED_DAYS} day
               and not coalesce(f.is_st, false)
               and (f.last_st_rn is null or f.rn - f.last_st_rn > {POST_ST_EXCLUDE_DAYS})
               and f.close >= {MIN_PRICE} as eligible
    from f left join stocks s using (code)
    order by code, date
    """)
    con.execute("drop table flagged")

    print(con.sql("""
        select count(*) as 行数, count(distinct code) as 股票数, min(date) as 起, max(date) as 止,
               count(*) filter (where ipo_date is null) as 无上市日的行,
               count(*) filter (where is_ex_date) as 除权日行,
               count(*) filter (where preclose_src = 'baostock') as 前收盘取自baostock的行,
               count(*) filter (where abs(preclose - preclose_derived) > 0.005) as 两种前收盘不一致的行,
               count(*) filter (where is_st) as ST行,
               count(*) filter (where is_st is null) as 无ST信息的行,
               count(*) filter (where is_limit_up and is_st) as ST且按10pct涨停,
               count(*) filter (where is_limit_up) as 涨停行,
               count(*) filter (where is_limit_up and eligible) as 涨停且纳入,
               count(*) filter (where is_over_limit and eligible) as 超涨停价且纳入,
               count(*) filter (where is_broken and eligible) as 炸板且纳入
        from bars_all
    """).df().T.to_string(header=False))
    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
