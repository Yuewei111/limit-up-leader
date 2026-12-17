"""第 2 步第九轮:同一份名单、同一个卖法,只有买入点不同,收益差在哪?(只用测算期)

两种买入点:
  A 涨停当天收盘价买(理论线,买不到)
  B 第二天开盘价买(模拟账户;开盘即涨停买不到)
卖法都是:连板不破一直拿,断板当天尾盘卖。

把名单按"第二天开盘买不买得到"分成两组,分别看从 A 点和 B 点算起的收益。
这里每个信号算一笔(不考虑仓位限制),毛收益,未扣成本。

输出: docs/research/round9_buy_point.json
用法: python -m research.round9_buy_point(要先跑 research.models)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from pipeline import config as C
from pipeline.db import connect
from research.models import MIN_SCORE, load, pick


def ret_from_close(picks: pd.DataFrame, bars: pd.DataFrame) -> np.ndarray:
    """涨停当天收盘价买入,之后第一个"没涨停也没封死跌停"的日子收盘卖。"""
    by = {c: (g["date"].to_numpy(), g["ac"].to_numpy(), g["is_limit_up"].to_numpy(), g["is_limit_down"].to_numpy())
          for c, g in bars.groupby("code", sort=False)}
    out = []
    for d, code in zip(picks["date"].to_numpy(), picks["code"]):
        dates, ac, up, down = by[code]
        i = int(np.searchsorted(dates, d))
        j = i + 1
        while j < len(dates) and (up[j] or down[j]):
            j += 1
        out.append(ac[j] / ac[i] - 1 if j < len(dates) else np.nan)
    return np.array(out)


def table(name: str, p: pd.DataFrame) -> list[dict]:
    rows = []
    for lab, d in (("第二天开盘即涨停(买不到)", p[~p["buyable"]]), ("第二天开盘买得到", p[p["buyable"]]), ("合计", p)):
        b = d[d["buyable"]]
        rows.append({
            "名单": name, "分组": lab, "只数": len(d), "占比%": round(len(d) / len(p) * 100, 1),
            "之后又连了几板(平均)": round(d["more_boards"].mean(), 2),
            "A 涨停当天收盘买%": round(d["ret_close"].mean() * 100, 2),
            "其中:当晚到次日开盘%": round(d["n1_open_gap_raw"].mean() * 100, 2),
            "B 第二天开盘买%": round(b["ret_hold_close"].mean() * 100, 2) if len(b) else None,
            "B 的胜率%": round((b["ret_hold_close"] > 0).mean() * 100, 1) if len(b) else None,
        })
    return rows


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 320)
    f, _ = load()
    preds = pd.read_parquet(C.DATA / "research_preds.parquet")[["date", "code", "s_rule", "s_ml"]]
    f = f.merge(preds, on=["date", "code"], how="left")
    con = connect()
    bars = con.execute("""
        select date, code, close * coalesce(hfq_factor, 1) as ac, is_limit_up, is_limit_down
        from bars where date >= date '2016-01-01' order by code, date
    """).df()
    con.close()
    bars["date"] = pd.to_datetime(bars["date"])
    bars = bars[bars["code"].isin(f["code"].unique())]
    f = f[f["ret_hold_close"].notna() | ~f["buyable"]].copy()
    f["ret_close"] = ret_from_close(f, bars)
    f = f[f["ret_close"].notna()]
    # 之后又连了几板:从信号日的下一个交易日起连续涨停的天数
    f["more_boards"] = np.where(f["hit"] == 1, f["boards_held"].fillna(0), 0)

    lists = {
        "规则打分版每天前 5(2019-2022)": pick(f[f["s_rule"].notna()], "s_rule", MIN_SCORE),
        "机器学习版每天前 5(2019-2022)": pick(f[f["s_ml"].notna()], "s_ml", MIN_SCORE),
        "总龙头(2016-2022)": f[f["is_mkt_top"] & (f["n_tier"] == 1) & (f["streak"] >= 3)],
        "独苗(2016-2022)": f[f["is_sole_tier"] == True],  # noqa: E712
        "全部涨停股(2016-2022)": f,
    }
    rows = []
    for name, p in lists.items():
        rows += table(name, p)
    print(pd.DataFrame(rows).to_string(index=False))
    (C.ROOT / "docs" / "research" / "round9_buy_point.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
