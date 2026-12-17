"""第 2 步第二十六轮:资金量大了、可以把选中的票都买一点("平铺"),结果会怎样。(只用测算期;检验年份 2019 至 2022)

用户的问题:几十万一百万的账户只买得起几只;如果有几十亿上百亿,可以平铺,是不是就能把"每笔 +3%"拿到手?
这里分三件事检验,都用定稿规格选出的交易(data/bottom_v1_research_trades.parquet,规格种子):
  一、平铺本身的效果:每只仓位从 20% 缩到 10%、5%、2%、1%,只数不限,看账户怎么变
      (注意:平铺要的是"只数多",不是"钱多"。一百万分成 100 份每份一万,主板股票也买得起一手)
  二、钱多的代价:大资金买卖会把价格推走。把每笔来回的成本在 0.55% 之外再加 0.3%、0.6%、1%、2%,看还剩多少
  三、容量:假设一只票一天最多买它当天成交额的 5%,不同规模的资金,选中的交易里有多少比例买得够

输出: docs/research/round26_capacity.json
用法: python -m research.round26_capacity
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from pipeline import config as C
from pipeline.db import connect
from research.round12_two_board_confirm import COST
from research import round25_position_sizing as r25
from research.round25_position_sizing import account

r25.MIN_STAKE = 0.001  # 定稿规格里"剩余现金不足总资产 3% 不再买"是为了不留零头;这里要试 1%、2% 的小仓位,所以放开

NAMES = {"B20": "一律拿 20 天", "B10": "一律拿 10 天", "M5": "破 5 或放量阴+分批止盈", "M10": "破 10 或放量阴"}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    tr = pd.read_parquet(C.DATA / "bottom_v1_research_trades.parquet")
    con = connect()
    cal = [pd.Timestamp(d) for (d,) in con.execute("select date from market where date >= date '2019-01-01' order by date").fetchall()]
    amt = con.execute("select date as day1, code, amount from bars where date >= date '2018-12-01'").df()
    con.close()
    amt["day1"] = pd.to_datetime(amt["day1"])
    tr = tr.merge(amt, on=["day1", "code"], how="left")
    cal_idx = {d: i for i, d in enumerate(cal)}
    years = np.array([d.year for d in cal])
    out = {}

    for cid, g in tr.groupby("candidate", sort=False):
        g = g.sort_values(["buy_date", "rk_score"], ascending=[True, False])
        sel_net = (g["ret"].mean() - COST) * 100
        print(f"\n\n================ {cid} {NAMES[cid]} ================")
        print(f"选中 {len(g)} 笔,每笔净收益 {sel_net:.2f}%")

        # 一、平铺
        rows = []
        for label, pct, mp, cap in (("定稿规格:分档 30/20/10%", None, 99, 2), ("每只 20%,最多 5 只", 0.20, 5, 99), ("每只 10%", 0.10, 99, 99),
                                    ("每只 5%", 0.05, 99, 99), ("每只 2%", 0.02, 99, 99), ("每只 1%", 0.01, 99, 99)):
            gg = g if pct is None else g.assign(stake=pct)
            a = account(gg, cal_idx, len(cal), mp, cap)
            y22 = (a["curve"][years == 2022][-1] / a["curve"][years == 2021][-1] - 1) * 100
            rows.append({"仓位": label, "成交笔数": a["n"], "成交占选中的%": round(a["n"] / len(g) * 100, 0), "平均仓位%": round(a["expo"], 0),
                         "累计%": round(a["cum"], 1), "回撤%": round(a["dd"], 1), "2022%": round(y22, 1), "成交的每笔净收益%": round(a["avg"], 2)})
        t1 = pd.DataFrame(rows)
        print("一、把仓位摊薄(成本不变):")
        print(t1.to_string(index=False))

        # 二、冲击成本(用每只 2% 的平铺账户)
        rows2 = []
        for extra in (0.0, 0.003, 0.006, 0.010, 0.020):
            gg = g.assign(stake=0.02, ret=g["ret"] - extra)
            a = account(gg, cal_idx, len(cal), 99, 99)
            rows2.append({"每笔来回额外成本%": extra * 100, "选中的每笔净收益%": round(sel_net - extra * 100, 2), "平铺账户累计%": round(a["cum"], 1),
                          "回撤%": round(a["dd"], 1)})
        t2 = pd.DataFrame(rows2)
        print("\n二、大资金的冲击成本(每只 2% 的平铺账户):")
        print(t2.to_string(index=False))

        # 三、容量
        a_ = g["amount"].dropna()
        cap_rows = []
        for fund, fname in ((1e6, "100 万"), (1e8, "1 亿"), (1e9, "10 亿"), (5e9, "50 亿"), (1e10, "100 亿")):
            need = fund * 0.02  # 每只 2%
            cap_rows.append({"资金规模": fname, "每只要买(万元)": round(need / 1e4, 0),
                             "占当天成交额不到 5% 的交易占比%": round(float((need <= 0.05 * a_).mean() * 100), 1),
                             "占当天成交额中位数的%": round(float(need / a_.median() * 100), 1)})
        t3 = pd.DataFrame(cap_rows)
        print(f"\n三、容量。选中股票信号日成交额:中位数 {a_.median() / 1e8:.1f} 亿元,最小的一成不到 {a_.quantile(0.1) / 1e8:.1f} 亿元")
        print(t3.to_string(index=False))
        out[cid] = {"selected": int(len(g)), "selected_net": round(float(sel_net), 2), "spread": rows, "impact": rows2, "capacity": cap_rows,
                    "amount_median_yi": round(float(a_.median() / 1e8), 2)}

    (C.ROOT / "docs" / "research" / "round26_capacity.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
