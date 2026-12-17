"""第 2 步第四轮:板块龙头连板时,买同板块里"还没涨停"的股票(补涨),能不能赚钱?(只用测算期)

前三轮的买入对象都是"今天已经涨停的股票"。这一轮换对象:
  板块龙头今天晋级(≥3 板),买同一个申万一级行业里今天没有涨停的股票。
两种买法:
  尾盘买:今天收盘价买入,明天收盘卖出(收盘前几分钟龙头是否封住已基本确定)
  次日买:明天开盘买入,后天开盘卖出
净收益 = 毛收益 − 0.55% 成本。

输出: docs/research/round4_sector_follow.json
用法: python -m research.round4_sector_follow
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from pipeline import config as C
from pipeline.db import connect

COST = 2 * C.SLIPPAGE + 2 * C.COMMISSION + C.STAMP_DUTY_OLD

GROUPS = {
    "全部未涨停的股票(对照)": "true",
    "板块龙头 ≥3 板且今天晋级": "s.sec_leader_adv and s.sec_max_streak >= 3",
    "同上,且板块今天涨停 ≥ 5 只": "s.sec_leader_adv and s.sec_max_streak >= 3 and s.sec_n_up >= 5",
    "同上(≥3 板晋级),且自己今天涨 3% 到 9%": "s.sec_leader_adv and s.sec_max_streak >= 3 and x.ret1 between 0.03 and 0.09",
    "同上(≥3 板晋级),且自己今天炸板": "s.sec_leader_adv and s.sec_max_streak >= 3 and x.is_broken",
    "同上(≥3 板晋级),且自己今天下跌": "s.sec_leader_adv and s.sec_max_streak >= 3 and x.ret1 < 0",
    "板块龙头 ≥5 板且今天晋级": "s.sec_leader_adv and s.sec_max_streak >= 5",
    "板块今天涨停 ≥ 8 只(不看龙头)": "s.sec_n_up >= 8",
    "板块今天涨停 ≥ 8 只,且自己今天涨 3% 到 9%": "s.sec_n_up >= 8 and x.ret1 between 0.03 and 0.09",
    "今天炸板(不看板块)": "x.is_broken",
}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 320)
    pd.set_option("display.max_colwidth", 50)
    con = connect()
    con.execute(f"set temp_directory = '{(C.DATA / 'duck_tmp').as_posix()}'")
    con.execute(f"""
    create temp table x as
    with b as (
        select b.date, b.code, b.eligible, b.is_limit_up, b.is_broken, b.close / b.preclose - 1 as ret1,
               substr(i.industry_code, 1, 2) as l1,
               b.close * coalesce(b.hfq_factor, 1) as ac, b.open * coalesce(b.hfq_factor, 1) as ao
        from bars b asof left join industry_hist i on b.code = i.code and b.date >= i.start_date
    )
    select *, lead(ao) over w as o1, lead(ac) over w as c1, lead(ao, 2) over w as o2,
           lead(date, 2) over w as d2
    from b window w as (partition by code order by date)
    """)
    rows = []
    for name, cond in GROUPS.items():
        d = con.execute(f"""
            select year(x.date) as y, count(*) as n,
                   avg(x.c1 / x.ac - 1) as close_close, avg(x.o1 / x.ac - 1) as overnight, avg(x.o2 / x.o1 - 1) as open_open
            from x join sector s on s.date = x.date and s.l1 = x.l1
            where x.eligible and not x.is_limit_up and x.date >= date '{C.RESEARCH_START}'
              and x.d2 < date '{C.HOLDOUT_START}' and ({cond})
            group by 1 order by 1
        """).df()
        tot = (d[["close_close", "overnight", "open_open"]].multiply(d["n"], axis=0).sum() / d["n"].sum())
        r = {"分组": name, "样本数": int(d["n"].sum()), "隔夜毛收益%": round(tot["overnight"] * 100, 2),
             "尾盘买净收益%": round((tot["close_close"] - COST) * 100, 2), "次日买净收益%": round((tot["open_open"] - COST) * 100, 2),
             "尾盘买为正的年数": int(((d["close_close"] - COST) > 0).sum()), "次日买为正的年数": int(((d["open_open"] - COST) > 0).sum())}
        for _, yr in d.iterrows():
            r[f"尾盘{int(yr['y'])}"] = round((yr["close_close"] - COST) * 100, 2)
        rows.append(r)
    con.close()
    print(pd.DataFrame(rows).to_string(index=False))
    (C.ROOT / "docs" / "research" / "round4_sector_follow.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
