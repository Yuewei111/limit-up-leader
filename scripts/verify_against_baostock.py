"""用已下载的 baostock 日线(自带交易所口径的前收盘价)核对数据库里的前收盘价和涨停判定。

只核对数据本身对不对,不看任何指标或模型的效果,所以允许读到回测期的日期。
结果写到 docs/probe/verify_baostock.json。
用法: python scripts/verify_against_baostock.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.config import DATA, ROOT  # noqa: E402
from pipeline.db import connect  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
con = connect(allow_holdout=True, reason="核对前收盘价和涨停判定是否与 baostock 一致,不涉及模型效果")
con.execute("set memory_limit = '3GB'")

con.execute(f"""
create temp table cmp as
with bs as (
    select cast(date as date) as date, split_part(code, '.', 2) as code,
           close as bs_close, preclose as bs_preclose, isST = '1' as bs_st,
           cast(round(close * 100) as bigint) = (cast(round(preclose * 100) as bigint) * 11 + 5) // 10 as bs_up
    from read_parquet('{(DATA / "daily_raw").as_posix()}/*.parquet')
    where tradestatus = '1' and volume > 0
)
select b.date, b.code, b.close, b.preclose, b.preclose_raw, b.is_ex_date, b.is_limit_up,
       bs.bs_close, bs.bs_preclose, bs.bs_up, bs.bs_st
from bars b join bs using (date, code)
""")

tot = con.execute("""
select count(*) as 行数, count(distinct code) as 股票数,
       count(*) filter (where abs(close - bs_close) > 0.005) as 收盘价不同,
       count(*) filter (where abs(preclose - bs_preclose) > 0.005) as 前收盘不同,
       count(*) filter (where abs(preclose_raw - bs_preclose) > 0.005) as 修正前的前收盘不同,
       count(*) filter (where is_ex_date) as 除权日行,
       count(*) filter (where is_ex_date and abs(preclose - bs_preclose) > 0.005) as 除权日前收盘不同,
       count(*) filter (where bs_up) as baostock涨停,
       count(*) filter (where is_limit_up) as 还原涨停,
       count(*) filter (where bs_up and not is_limit_up) as 漏判,
       count(*) filter (where is_limit_up and not bs_up) as 多判
from cmp
""").df().iloc[0].to_dict()
for k, v in tot.items():
    print(f"{k}: {int(v)}")

diff = con.execute("""
select date, code, close, preclose, preclose_raw, bs_preclose, is_ex_date, is_limit_up, bs_up
from cmp where abs(preclose - bs_preclose) > 0.005 order by date
""").df()
print(f"\n前收盘不同的行(共 {len(diff)},列前 30):")
print(diff.head(30).to_string(index=False))
print("\n按年分布:", diff.groupby(diff["date"].dt.year).size().to_dict())
print("其中差 1 分的:", int(((diff["preclose"] - diff["bs_preclose"]).abs() < 0.015).sum()))

flag = con.execute("""
select date, code, close, preclose, preclose_raw, bs_preclose, is_ex_date, is_limit_up, bs_up
from cmp where is_limit_up <> bs_up order by date
""").df()
print(f"\n涨停判定不同的行(共 {len(flag)}):")
print(flag.to_string(index=False))

out = ROOT / "docs" / "probe" / "verify_baostock.json"
out.write_text(json.dumps({"summary": {k: int(v) for k, v in tot.items()},
                           "preclose_diff": diff.head(500).to_dict("records"),
                           "flag_diff": flag.to_dict("records")}, ensure_ascii=False, indent=2, default=str),
               encoding="utf-8")
print("\n已写入", out)
