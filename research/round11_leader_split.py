"""第 2 步第十一轮:分仓只打龙头。(只用测算期 2016 至 2022 年)

和第十轮的区别只有仓位:每只只用一部分资金,可以同时拿几只。
买卖规则不变:次日开盘买(开盘涨停买不到就放弃),连板不破一直拿,断板当天尾盘卖。
"龙头"试了四种定义,仓位试了三档,都不训练任何东西。

输出: docs/research/round11_leader_split.json
用法: python -m research.round11_leader_split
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
    "总龙头:全市场最高板且只有它一只,≥3 板": lambda f: f["is_mkt_top"] & (f["n_tier"] == 1) & (f["streak"] >= 3),
    "最高板:并列的都算,≥3 板": lambda f: f["is_mkt_top"] & (f["streak"] >= 3),
    "独苗:某个高度只有它一只,≥2 板": lambda f: f["is_sole_tier"] == True,  # noqa: E712
    "板块龙头:板块内最高板且只有它一只,≥3 板": lambda f: (f["is_sec_top"] == True) & (f["sec_n_same"] == 1) & (f["streak"] >= 3),  # noqa: E712
}
SIZES = [(0.20, 5), (0.33, 3), (0.50, 2)]  # (每只占比, 最多同时几只)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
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

    rows = []
    for name, fn in DEFS.items():
        p = f[fn(f)].sort_values(["date", "streak", "amount"], ascending=[True, False, False]).groupby("date").head(5).copy()
        p["rank"] = p.groupby("date").cumcount() + 1
        for pct, n in SIZES:
            for gate in (False, True):
                daily, trades = sim.run(p[["date", "code", "rank"]], bars, cal, tiers, use_gate=gate,
                                        sell_rule="break_close", position_pct=pct, max_positions=n)
                s = sim.summarize(daily, trades)
                yr = daily.assign(y=daily["date"].dt.year).groupby("y")["equity"].last()
                prev = [C.INITIAL_CASH] + yr.tolist()[:-1]
                years = {int(y): round((v / p0 - 1) * 100, 1) for (y, v), p0 in zip(yr.items(), prev)}
                rows.append({"龙头的定义": name, "仓位": f"每只 {int(pct * 100)}%,最多 {n} 只", "情绪开关": "开" if gate else "关",
                             "累计%": s["累计收益%"], "年化%": s["年化收益%"], "最大回撤%": s["最大回撤%"], "交易笔数": s["交易笔数"],
                             "胜率%": s["胜率%"], "每笔平均%": s["平均每笔收益%"], "平均持仓只数": round(daily["n_pos"].mean(), 2),
                             "赚钱年数": sum(v > 0 for v in years.values()), **{f"{y}": v for y, v in years.items()}})
    print(pd.DataFrame(rows).to_string(index=False))
    (C.ROOT / "docs" / "research" / "round11_leader_split.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
