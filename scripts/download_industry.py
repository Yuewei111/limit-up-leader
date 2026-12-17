"""下载行业分类和沪深 300 指数。

- 申万行业分类的历史变动表(一次请求):每行是"某只股票从某天起归入某个行业"。
  用它可以知道历史上某一天股票属于哪个行业,避免拿今天的分类去套过去。
- 申万行业代码对应的名称(一级、二级、三级)。
- 沪深 300 指数日线,模拟账户的对比基准。

输出: data/industry_sw_hist.csv, data/industry_sw_names.csv, data/hs300.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import truststore

# 申万网站的证书链不完整,Python 自带的证书库验不过;改用 Windows 系统的证书库来验(不是关掉验证)
truststore.inject_into_ssl()

import akshare as ak  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)

    hist = ak.stock_industry_clf_hist_sw()
    print("行业变动表", hist.shape, hist.columns.tolist())
    print(hist.head(5).to_string())
    if len(hist) < 3000:
        raise SystemExit("行业变动表行数不正常")
    hist.to_csv(DATA / "industry_sw_hist.csv", index=False, encoding="utf-8-sig")

    names = []
    for fn, lv in ((ak.sw_index_first_info, 1), (ak.sw_index_second_info, 2), (ak.sw_index_third_info, 3)):
        try:
            d = fn()
            d["level"] = lv
            names.append(d)
            print(f"申万 {lv} 级", d.shape, d.columns.tolist())
        except Exception as e:  # noqa: BLE001
            print(f"申万 {lv} 级名称失败: {type(e).__name__}: {e}")
    if names:
        pd.concat(names, ignore_index=True).to_csv(DATA / "industry_sw_names.csv", index=False, encoding="utf-8-sig")

    idx = ak.stock_zh_index_daily(symbol="sh000300")
    print("沪深300", idx.shape, idx["date"].min(), idx["date"].max())
    idx.to_csv(DATA / "hs300.csv", index=False, encoding="utf-8-sig")
