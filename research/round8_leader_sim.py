"""第 2 步第八轮:改成"断板当天尾盘卖"之后,龙头类打法的模拟账户。(只用测算期)

第二轮 A3 表里,改用尾盘卖之后有两种打法的平均净收益转正:
  独苗    这个连板高度只有它一只(≥2 板)
  总龙头  全市场最高板,且只有它一只(≥3 板)
这两种都是直接按条件筛选,不训练任何东西,所以可以在整个测算期(2016 至 2022)上跑模拟账户。
同时跑"断板次日开盘卖"(需求文档原规则)做对比。

输出: docs/research/round8_leader_sim.json
用法: python -m research.round8_leader_sim
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from pipeline import config as C
from pipeline import sim
from pipeline.db import connect
from research.models import load

PLAYS = {
    "独苗(≥2 板,本高度只有一只)": lambda f: f["is_sole_tier"] == True,  # noqa: E712
    "总龙头(≥3 板,全市场最高且只有一只)": lambda f: f["is_mkt_top"] & (f["n_tier"] == 1) & (f["streak"] >= 3),
    "独苗,且 ≥3 板": lambda f: (f["is_sole_tier"] == True) & (f["streak"] >= 3),  # noqa: E712
    "全部 ≥2 板(对照)": lambda f: f["streak"] >= 2,
}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 320)
    f, market = load()
    con = connect()
    bars = con.execute(f"""
        select date, code, open, close, hfq_factor, limit_c, is_limit_up, open_at_limit, open_at_down, is_limit_down
        from bars where date >= date '{C.RESEARCH_START}' and code in (select unnest(?))
    """, [sorted(f[f["streak"] >= 2]["code"].unique())]).df()
    con.close()
    bars["date"] = pd.to_datetime(bars["date"])
    cal = [d for d in market["date"] if d >= pd.Timestamp(C.RESEARCH_START)]
    tiers = dict(zip(market["date"], market["tier"]))
    hs = pd.read_csv(C.DATA / "hs300.csv", parse_dates=["date"])
    hs = hs[(hs["date"] >= cal[0]) & (hs["date"] <= cal[-1])].set_index("date")["close"]
    hs_year = hs.groupby(hs.index.year).last().pct_change()
    hs_year.iloc[0] = hs.groupby(hs.index.year).last().iloc[0] / hs.iloc[0] - 1

    rows = []
    for name, fn in PLAYS.items():
        p = f[fn(f)].sort_values(["date", "streak", "amount"], ascending=[True, False, False])
        p = p.groupby("date").head(C.MAX_PICKS).copy()
        p["rank"] = p.groupby("date").cumcount() + 1
        for rule, rname in (("break_close", "断板当天尾盘卖"), ("next_open", "断板次日开盘卖")):
            for gate in (False, True):
                daily, trades = sim.run(p[["date", "code", "rank"]], bars, cal, tiers, use_gate=gate, sell_rule=rule)
                s = sim.summarize(daily, trades)
                yr = daily.assign(y=daily["date"].dt.year).groupby("y")["equity"].last()
                prev = [C.INITIAL_CASH] + yr.tolist()[:-1]
                s.update({f"{y}年%": round((v / p0 - 1) * 100, 1) for (y, v), p0 in zip(yr.items(), prev)})
                rows.append({"打法": name, "卖出": rname, "情绪开关": "开" if gate else "关", "名单只数": len(p), **s})
                if rule == "break_close" and not gate and name.startswith("独苗(≥2"):
                    daily.to_csv(C.ROOT / "docs" / "research" / "sim_sole_daily.csv", index=False, encoding="utf-8-sig")
                    trades.to_csv(C.ROOT / "docs" / "research" / "sim_sole_trades.csv", index=False, encoding="utf-8-sig")
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    print("\n沪深 300 逐年%:", {int(k): round(v * 100, 1) for k, v in hs_year.items()},
          "累计%:", round((hs.iloc[-1] / hs.iloc[0] - 1) * 100, 1))
    (C.ROOT / "docs" / "research" / "round8_leader_sim.json").write_text(json.dumps(
        {"sims": rows, "hs300_by_year_pct": {int(k): round(v * 100, 1) for k, v in hs_year.items()},
         "hs300_total_pct": round((hs.iloc[-1] / hs.iloc[0] - 1) * 100, 1)}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
