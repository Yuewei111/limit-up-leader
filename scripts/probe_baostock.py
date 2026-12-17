"""第 0 步:试跑 baostock,回答四个问题。

1. 日线是否带 preclose、isST、tradestatus,2016 年能否取到。
2. isST 是否随时间变化(历史上某天是否 ST),还是只有当前状态。
3. 已退市股票是否还在(幸存者偏差)。
4. 用文档第 10 节的涨停判定规则,能否对上东方财富涨停池(只核对主板)。

只读真实接口。结果写到 docs/probe/baostock_probe.json。
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import baostock as bs
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "probe"
sys.stdout.reconfigure(encoding="utf-8")
FIELDS = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,isST"
report: dict = {"run_at": datetime.now().isoformat(timespec="seconds")}


def q(rs) -> pd.DataFrame:
    if rs.error_code != "0":
        raise RuntimeError(f"{rs.error_code} {rs.error_msg}")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    return pd.DataFrame(rows, columns=rs.fields)


def kline(code: str, start: str, end: str) -> pd.DataFrame:
    return q(bs.query_history_k_data_plus(code, FIELDS, start_date=start, end_date=end,
                                          frequency="d", adjustflag="3"))  # 3 = 不复权


def bs_code(code: str) -> str:
    return ("sh." if code.startswith("6") else "sz.") + code


def limit_price(preclose: str) -> Decimal:
    return (Decimal(preclose) * Decimal("1.1")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


lg = bs.login()
print("login:", lg.error_code, lg.error_msg)

# 1. 字段和 2016 年数据
df = kline("sz.000001", "2016-01-01", "2016-01-31")
print("\n[1] sz.000001 2016-01:", len(df), "行"); print(df.head(3).to_string())
report["kline_2016"] = {"rows": len(df), "columns": list(df.columns), "head": df.head(3).to_dict("records")}

# 2. isST 是否有历史:逐个看状态切换的日期
st_hist = {}
for code in ["sz.000004", "sh.600145", "sz.002075", "sh.600519"]:
    t0 = time.time()
    d = kline(code, "2016-01-01", "2026-11-09")
    if d.empty:
        st_hist[code] = {"rows": 0}
        print(f"\n[2] {code}: 无数据"); continue
    flips = d[d["isST"] != d["isST"].shift()][["date", "isST"]]
    st_hist[code] = {"rows": len(d), "first": d["date"].iloc[0], "last": d["date"].iloc[-1],
                     "st_days": int((d["isST"] == "1").sum()),
                     "flips": flips.to_dict("records")[:20], "seconds": round(time.time() - t0, 2)}
    print(f"\n[2] {code}: {len(d)} 行 {d['date'].iloc[0]}~{d['date'].iloc[-1]}, ST 天数={st_hist[code]['st_days']}, "
          f"切换点={flips.values.tolist()[:10]}, 用时 {st_hist[code]['seconds']}s")
report["isST_history"] = st_hist

# 3. 退市股
basic = q(bs.query_stock_basic())
print("\n[3] query_stock_basic 列:", list(basic.columns), "行数:", len(basic))
stk = basic[basic["type"] == "1"]
main = stk[stk["code"].str.match(r"^(sh\.60|sz\.00)")]
delisted = main[main["status"] == "0"]
print("股票:", len(stk), " 主板:", len(main), " 其中已退市:", len(delisted))
print(delisted.head(5).to_string())
print("主板 ipoDate 为空的:", int((main["ipoDate"] == "").sum()))
report["stock_basic"] = {"columns": list(basic.columns), "stocks": len(stk), "main_board": len(main),
                         "main_board_delisted": len(delisted),
                         "delisted_sample": delisted.head(5).to_dict("records")}
if len(delisted):
    c = delisted.sort_values("outDate")["code"].iloc[len(delisted) // 2]
    d = kline(c, "2016-01-01", "2026-11-09")
    print(f"退市股 {c} 的日线: {len(d)} 行", (d["date"].iloc[0], d["date"].iloc[-1]) if len(d) else "")
    report["delisted_kline"] = {"code": c, "rows": len(d), "last": d["date"].iloc[-1] if len(d) else None}

all_2016 = q(bs.query_all_stock(day="2016-06-01"))
print("query_all_stock(2016-06-01):", len(all_2016), "行, 列:", list(all_2016.columns))
report["all_stock_2016"] = {"rows": len(all_2016), "columns": list(all_2016.columns)}

ind = q(bs.query_stock_industry())
print("query_stock_industry:", len(ind), "行, 列:", list(ind.columns)); print(ind.head(3).to_string())
report["industry"] = {"rows": len(ind), "columns": list(ind.columns), "head": ind.head(3).to_dict("records")}

# 4. 涨停规则 对 东方财富涨停池(只看主板),用已存档的最近一天
days = sorted(p.name for p in (ROOT / "archive" / "raw").iterdir() if p.is_dir() and p.name.isdigit())
day = days[-1]
iso = f"{day[:4]}-{day[4:6]}-{day[6:]}"
zt = pd.read_csv(ROOT / "archive" / "raw" / day / "zt.csv", dtype={"代码": str})
zt_main = zt[zt["代码"].str.match(r"^(60|00)")]
rows = []
t0 = time.time()
for code, name in zip(zt_main["代码"], zt_main["名称"]):
    d = kline(bs_code(code), iso, iso)
    if d.empty:
        rows.append({"code": code, "name": name, "verdict": "baostock 无数据"}); continue
    r = d.iloc[0]
    lp = limit_price(r["preclose"])
    close, low = Decimal(r["close"]).quantize(Decimal("0.01")), Decimal(r["low"]).quantize(Decimal("0.01"))
    rows.append({"code": code, "name": name, "preclose": r["preclose"], "close": str(close), "limit": str(lp),
                 "isST": r["isST"], "rule_says_limit_up": close >= lp, "one_word": low == lp})
chk = pd.DataFrame(rows)
agree = int(chk.get("rule_says_limit_up", pd.Series(dtype=bool)).fillna(False).sum())
print(f"\n[4] {day} 东财涨停池 {len(zt)} 只, 主板 {len(zt_main)} 只; 规则判为涨停 {agree} 只; "
      f"一字板 {int(chk['one_word'].fillna(False).sum())} 只; 每只用时 {(time.time() - t0) / max(len(zt_main), 1):.2f}s")
bad = chk[chk["rule_says_limit_up"] != True]  # noqa: E712
if len(bad):
    print("对不上的:"); print(bad.to_string())
report["rule_vs_pool"] = {"day": day, "pool_total": len(zt), "pool_main_board": len(zt_main), "rule_agree": agree,
                          "one_word": int(chk["one_word"].fillna(False).sum()),
                          "mismatch": bad.to_dict("records")}

bs.logout()
(OUT / "baostock_probe.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print("已写入", OUT / "baostock_probe.json")
