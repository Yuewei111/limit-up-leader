"""第 2 步第十轮:全仓只打总龙头。(只用测算期 2016 至 2022 年)

规则:同一时间只拿一只股票,买入时用全部资金。
  买入  收盘后看谁是总龙头,下一个交易日开盘买;开盘即涨停买不到就放弃,不换别的。
  卖出  连板不破一直拿;断板当天尾盘卖(买入当天不能卖)。手里有票的时候不看新信号。
  成本  和模拟账户一样。
"总龙头"试了几种定义,都不训练任何东西,所以整个测算期都能跑。

输出: docs/research/round10_leader_all_in.json
用法: python -m research.round10_leader_all_in
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from pipeline import config as C
from pipeline import sim
from pipeline.db import connect
from research.models import load

DEFS = {
    "最高板且只有它一只,≥3 板": lambda f: f["is_mkt_top"] & (f["n_tier"] == 1) & (f["streak"] >= 3),
    "最高板且只有它一只,≥4 板": lambda f: f["is_mkt_top"] & (f["n_tier"] == 1) & (f["streak"] >= 4),
    "最高板且只有它一只,≥5 板": lambda f: f["is_mkt_top"] & (f["n_tier"] == 1) & (f["streak"] >= 5),
    "最高板且只有它一只,≥2 板": lambda f: f["is_mkt_top"] & (f["n_tier"] == 1) & (f["streak"] >= 2),
    "最高板(并列时取成交额最大的一只),≥3 板": lambda f: f["is_mkt_top"] & (f["streak"] >= 3),
}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    f, market = load()
    con = connect()
    bars = con.execute(f"""
        select date, code, open, close, hfq_factor, limit_c, is_limit_up, open_at_limit, open_at_down, is_limit_down
        from bars where date >= date '{C.RESEARCH_START}' and code in (select unnest(?))
    """, [sorted(f[f["is_mkt_top"]]["code"].unique())]).df()
    con.close()
    bars["date"] = pd.to_datetime(bars["date"])
    cal = [d for d in market["date"] if d >= pd.Timestamp(C.RESEARCH_START)]
    tiers = dict(zip(market["date"], market["tier"]))
    hs = pd.read_csv(C.DATA / "hs300.csv", parse_dates=["date"])
    hs = hs[(hs["date"] >= cal[0]) & (hs["date"] <= cal[-1])].set_index("date")["close"]
    last = hs.groupby(hs.index.year).last()
    hs_year = {int(y): round((v / p - 1) * 100, 1) for (y, v), p in zip(last.items(), [hs.iloc[0]] + last.tolist()[:-1])}

    rows, detail = [], {}
    for name, fn in DEFS.items():
        p = f[fn(f)].sort_values(["date", "amount"], ascending=[True, False]).groupby("date").head(1).copy()
        p["rank"] = 1
        for rule, rname in (("break_close", "断板当天尾盘卖"), ("next_open", "断板次日开盘卖")):
            for gate in (False, True):
                daily, trades = sim.run(p[["date", "code", "rank"]], bars, cal, tiers, use_gate=gate, sell_rule=rule,
                                        position_pct=1.0, max_positions=1)
                s = sim.summarize(daily, trades)
                yr = daily.assign(y=daily["date"].dt.year).groupby("y")["equity"].last()
                prev = [C.INITIAL_CASH] + yr.tolist()[:-1]
                years = {int(y): round((v / p0 - 1) * 100, 1) for (y, v), p0 in zip(yr.items(), prev)}
                done = trades[trades["status"] == "已卖出"]
                rows.append({"总龙头的定义": name, "卖出": rname, "情绪开关": "开" if gate else "关", "信号数": len(p),
                             "累计%": s["累计收益%"], "年化%": s["年化收益%"], "最大回撤%": s["最大回撤%"], "交易笔数": s["交易笔数"],
                             "胜率%": s["胜率%"], "每笔平均%": s["平均每笔收益%"],
                             "单笔最大亏损%": round(done["ret"].min() * 100, 1) if len(done) else None,
                             "单笔最大盈利%": round(done["ret"].max() * 100, 1) if len(done) else None,
                             "开盘涨停买不到": s["其中开盘即涨停"], "空仓天数%": s["空仓天数占比%"],
                             "赚钱年数": sum(v > 0 for v in years.values()), **{f"{y}": v for y, v in years.items()}})
                if rule == "break_close" and not gate and name.endswith("≥3 板") and "只有它一只" in name:
                    daily.to_csv(C.ROOT / "docs" / "research" / "sim_leader_all_in_daily.csv", index=False, encoding="utf-8-sig")
                    trades.to_csv(C.ROOT / "docs" / "research" / "sim_leader_all_in_trades.csv", index=False, encoding="utf-8-sig")
                    q = done["ret"].quantile([.05, .25, .5, .75, .95]).mul(100).round(1).to_dict()
                    top5 = done.nlargest(5, "ret")
                    detail = {"收益分位数%": {str(k): v for k, v in q.items()},
                              "最赚的 5 笔占全部盈利的比例%": round(top5["pnl"].sum() / done[done["pnl"] > 0]["pnl"].sum() * 100, 1),
                              "去掉最赚的 5 笔后的每笔平均%": round(done.drop(top5.index)["ret"].mean() * 100, 2)}
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    print("\n沪深 300 逐年%:", hs_year, " 累计%:", round((hs.iloc[-1] / hs.iloc[0] - 1) * 100, 1))
    print("主定义(只有它一只、≥3 板、尾盘卖、不看情绪)的细节:", detail)
    (C.ROOT / "docs" / "research" / "round10_leader_all_in.json").write_text(json.dumps(
        {"sims": rows, "hs300_by_year_pct": hs_year, "hs300_total_pct": round((hs.iloc[-1] / hs.iloc[0] - 1) * 100, 1),
         "detail": detail}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
