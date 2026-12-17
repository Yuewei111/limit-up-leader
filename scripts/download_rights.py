"""下载东方财富的配股一览表(一次请求,约一千行),存到 data/rights_issue_em.csv。

用途:深市股票配股后复牌那天,交易所不调整前收盘价(涨跌幅仍按停牌前收盘价算),
而复权因子在这一天是变的。build_db 用这张表把这些日子挑出来,不做除权修正。
"""
from __future__ import annotations

import sys
from pathlib import Path

import akshare as ak

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    df = ak.stock_pg_em()
    if len(df) < 500:
        raise SystemExit(f"配股表只有 {len(df)} 行,不正常,不覆盖旧文件")
    out = ROOT / "data" / "rights_issue_em.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"配股表 {len(df)} 行,已写入 {out}")
