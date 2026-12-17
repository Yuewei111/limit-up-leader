"""第 2 步第二十一轮:先判断行情,再决定怎么卖。(只用测算期 2016 至 2022 年)

第二十轮看到:2016 至 2018 年跑得快的卖法好,2019 年以后拿得久的好。
这一轮检验:如果在买入前就能判断当时是"好行情"还是"坏行情",分别用不同的卖法,会不会更好。

行情只用买入前一天(信号日)收盘时已知的数据判断。"全市场指数"= 主板所有股票每天平均涨跌幅累乘出来的等权指数。
事先写好的六种判断方法(好行情的定义):
  R1 指数在 60 日线上方          ← 事先指定的主方案
  R2 指数在 120 日线上方
  R3 20 日线在 60 日线上方
  R4 近 60 日指数上涨
  R5 指数离一年内最高点不到 10%
  R6 近 20 日平均上涨家数占比超过一半
事先写好的四种做法:
  P1 好行情拿 20 天,坏行情拿 3 天                          ← 事先指定的主方案
  P2 好行情拿 20 天,坏行情不买
  P3 都拿 20 天,但持有期间哪天行情转坏,当天尾盘就卖(买入时是坏行情的也照买)
  P4 好行情才买,拿 20 天,持有期间行情转坏当天尾盘就卖
对照:一律拿 3 天 / 10 天 / 20 天。都不加止损(第二十轮显示止损没有帮助)。

检验分三层:全部交易的前段(2016 至 2018)、后段(2019 至 2022),以及模型选中的交易。
最后用主方案 R1 + P1 的收益当标签重新训练模型,和"一律拿 10 天""一律拿 20 天"比。

输出: docs/research/round21_regime_exit.json
用法: python -m research.round21_regime_exit
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from pipeline import config as C
from pipeline.db import connect
from research.round12_two_board_confirm import COST, portfolio
from research.round18_bottom_model import PARAMS, build_trades
from research.round19_bottom_model_robust import walk
from research.round20_exit_study import BIG, K, SPLIT, STOCK_FEATS, Sim, first, load_paths

REGIMES = {"R1 指数在 60 日线上": "r1", "R2 指数在 120 日线上": "r2", "R3 20 日线在 60 日线上": "r3", "R4 近 60 日上涨": "r4",
           "R5 离一年高点不到 10%": "r5", "R6 近 20 日上涨家数过半": "r6"}


def market_regimes() -> pd.DataFrame:
    con = connect()
    m = con.execute("select date, mkt_ret, adv_ratio from market order by date").df()
    con.close()
    m["date"] = pd.to_datetime(m["date"])
    idx = (1 + m["mkt_ret"].fillna(0)).cumprod()
    ma = {n: idx.rolling(n).mean() for n in (20, 60, 120)}
    m["r1"], m["r2"], m["r3"] = idx > ma[60], idx > ma[120], ma[20] > ma[60]
    m["r4"] = idx / idx.shift(60) - 1 > 0
    m["r5"] = idx / idx.rolling(250, min_periods=120).max() > 0.90
    m["r6"] = m["adv_ratio"].rolling(20).mean() > 0.5
    return m


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_colwidth", 34)
    r, cal, _ = build_trades()
    T = r[r["exit"].str.startswith("C")].reset_index(drop=True)
    P = load_paths(T)
    keep = P["ok"]
    T = T[keep].reset_index(drop=True)
    P = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in P.items()}
    S = Sim(P)
    m = market_regimes()
    mdates = m["date"].to_numpy().astype("datetime64[D]")
    year = T["year"].to_numpy()
    early, late = year < SPLIT, year >= SPLIT

    base_ret, base_day = S.run("收盘破阳线开盘价", "无", "无", "无", 10)
    dC = T.assign(ret=base_ret, sell_date=P["dates"][S.rows, base_day].astype("datetime64[ns]"))
    wC = walk(dC, STOCK_FEATS, PARAMS)
    sel_key = set(zip(wC[wC["q90"]]["code"], wC[wC["q90"]]["buy_date"]))
    picked = np.array([(c, d) in sel_key for c, d in zip(T["code"], T["buy_date"])])
    print(f"交易 {len(T)} 笔(前段 {int(early.sum())},后段 {int(late.sum())}),模型选中 {int(picked.sum())} 笔")

    hold = {n: S.run("无", "无", "无", "无", n) for n in (3, 5, 10, 20, 30)}
    net = lambda x, mk: round(float((x[mk].mean() - COST) * 100), 2) if mk.any() else None  # noqa: E731
    sig_pos = np.searchsorted(mdates, T["day1"].to_numpy().astype("datetime64[D]"))  # 信号日在行情表里的位置
    path_pos = np.clip(np.searchsorted(mdates, P["dates"]), 0, len(mdates) - 1)       # 每笔交易每一天在行情表里的位置

    def turn_bad(col: str, n: int):
        """拿 n 天,但持有期间哪天收盘后行情转坏就当天尾盘卖。"""
        bad = ~m[col].to_numpy()[path_pos]
        e = np.minimum(first(bad), n)
        day = S.nxt[S.rows, e].astype(np.int64)
        return S.c[S.rows, day] - 1, day

    # ---------- 一、好行情和坏行情里,拿几天各是什么结果 ----------
    out = {"regimes": {}}
    summary = []
    for rname, col in REGIMES.items():
        good = m[col].to_numpy()[sig_pos]
        rows = []
        for seg, mk in (("前段", early), ("后段", late), ("模型选中", picked)):
            for gname, gm in (("好行情", good), ("坏行情", ~good)):
                rows.append({"样本": seg, "行情": gname, "笔数": int((mk & gm).sum()), **{f"拿 {n} 天%": net(hold[n][0], mk & gm) for n in (3, 5, 10, 20, 30)}})
        tab = pd.DataFrame(rows)
        tab["20 天比 3 天多%"] = (tab["拿 20 天%"] - tab["拿 3 天%"]).round(2)
        if col == "r1":
            print(f"\n一、{rname}:好行情占信号日的 {good.mean() * 100:.0f}%。两种行情里拿几天的结果:")
            print(tab.to_string(index=False))

        # ---------- 二、四种做法 ----------
        tb_ret, tb_day = turn_bad(col, 20)
        pol = {
            "一律拿 3 天": (hold[3][0], np.ones(len(T), bool)), "一律拿 10 天": (hold[10][0], np.ones(len(T), bool)),
            "一律拿 20 天": (hold[20][0], np.ones(len(T), bool)),
            "P1 好行情 20 天,坏行情 3 天": (np.where(good, hold[20][0], hold[3][0]), np.ones(len(T), bool)),
            "P2 好行情 20 天,坏行情不买": (hold[20][0], good),
            "P3 都买,行情转坏就卖": (tb_ret, np.ones(len(T), bool)),
            "P4 好行情才买,转坏就卖": (tb_ret, good),
        }
        prow = []
        for pname, (ret, trade) in pol.items():
            row = {"做法": pname, "前段%": net(ret, early & trade), "后段%": net(ret, late & trade), "模型选中%": net(ret, picked & trade),
                   "模型选中笔数": int((picked & trade).sum()), "模型选中胜率%": round(float((ret[picked & trade] > COST).mean() * 100), 1)}
            for y in (2019, 2020, 2021, 2022):
                row[str(y)] = net(ret, picked & trade & (year == y))
            prow.append(row)
        pt = pd.DataFrame(prow)
        if col == "r1":
            print(f"\n二、用 {rname} 判断行情,各种做法(2019 至 2022 四列是模型选中的交易):")
            print(pt.to_string(index=False))
        b20 = pt[pt["做法"] == "一律拿 20 天"].iloc[0]
        for pname in ("P1 好行情 20 天,坏行情 3 天", "P2 好行情 20 天,坏行情不买", "P3 都买,行情转坏就卖", "P4 好行情才买,转坏就卖"):
            x = pt[pt["做法"] == pname].iloc[0]
            summary.append({"判断方法": rname, "做法": pname[:2], "前段%": x["前段%"], "后段%": x["后段%"], "模型选中%": x["模型选中%"],
                            "比一律 20 天:前段": round(x["前段%"] - b20["前段%"], 2), "后段": round(x["后段%"] - b20["后段%"], 2),
                            "模型选中": round(x["模型选中%"] - b20["模型选中%"], 2)})
        out["regimes"][rname] = {"good_share": round(float(good.mean()) * 100, 1), "by_hold": rows, "policies": prow}

    sm = pd.DataFrame(summary)
    print("\n三、六种判断方法 × 四种做法,和'一律拿 20 天'比(后三列是差值,正数表示更好):")
    print(sm.to_string(index=False))
    both = sm[(sm["比一律 20 天:前段"] > 0) & (sm["后段"] > 0) & (sm["模型选中"] > 0)]
    print(f"24 种里,前段、后段、模型选中三处都比'一律拿 20 天'好的有 {len(both)} 种;前段和后段都更好的 {int(((sm['比一律 20 天:前段'] > 0) & (sm['后段'] > 0)).sum())} 种。")
    print("按做法平均:")
    print(sm.groupby("做法")[["比一律 20 天:前段", "后段", "模型选中"]].mean().round(2).to_string())
    out["summary"] = summary

    # ---------- 四、用主方案的收益当标签重新训练 ----------
    good1 = m["r1"].to_numpy()[sig_pos]
    tb_ret, tb_day = turn_bad("r1", 20)
    labels = {
        "一律拿 10 天": (hold[10][0], hold[10][1], None),
        "一律拿 20 天": (hold[20][0], hold[20][1], None),
        "R1 + P1 好行情 20 天,坏行情 3 天": (np.where(good1, hold[20][0], hold[3][0]), np.where(good1, hold[20][1], hold[3][1]), None),
        "R1 + P2 好行情才买,拿 20 天": (hold[20][0], hold[20][1], good1),
        "R1 + P4 好行情才买,转坏就卖": (tb_ret, tb_day, good1),
    }
    cal19 = [d for d in cal if d.year >= 2019]
    mrows = []
    for name, (ret, day, only) in labels.items():
        d = T.assign(ret=ret, sell_date=P["dates"][S.rows, day].astype("datetime64[ns]"))
        if only is not None:
            d = d[only].reset_index(drop=True)
        w = walk(d, STOCK_FEATS, PARAMS)
        row = {"做法": name, "排序相关": round(w["pred"].corr(w["ret"], method="spearman"), 3)}
        for q in (85, 90, 95):
            gq = w[w[f"q{q}"]]
            row[f"前{100 - q}%:净收益%"] = round((gq["ret"].mean() - COST) * 100, 2) if len(gq) else None
        g10 = w[w["q90"]]
        ys = {str(y): round((gg["ret"].mean() - COST) * 100, 2) for y, gg in g10.groupby("year")}
        pf = portfolio(g10, cal19) if len(g10) else {}
        row |= {"前10%:笔数": len(g10), "胜率%": round((g10["ret"] > COST).mean() * 100, 1), "中位数%": round((g10["ret"].median() - COST) * 100, 2),
                **ys, "为正年数": sum(v > 0 for v in ys.values()), "账户累计%": pf.get("累计%"), "账户最大回撤%": pf.get("最大回撤%"),
                **{f"账户{k}": v for k, v in pf.items() if k.isdigit()}}
        mrows.append(row)
    print("\n四、换成这些做法重新训练模型(只用个股和板块指标,2019 至 2022 逐年滚动,前 10% 门槛):")
    print(pd.DataFrame(mrows).to_string(index=False))
    out["retrained"] = mrows

    (C.ROOT / "docs" / "research" / "round21_regime_exit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
