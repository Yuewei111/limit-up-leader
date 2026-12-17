"""第 2 步第二十三轮:同一天符合条件的票多于空位时,买哪几只。(只用测算期 2016 至 2022 年)

起因:数据库重建后信号只少了 0.7%,"一律拿 20 天"的账户就从 +298% 变成 +26%。
之前的研究脚本是按股票代码顺序先到先得,成交哪些是随意的。用户提出应该再筛一遍,比如按板块筛。

对四个定稿候选(模型和卖法都不动),只改"当天多于空位时先买谁",事先写好这些规则:
  A 代码顺序            原来的做法(对照)
  B 随机               打乱 200 次,看中位数和波动范围(这是"没有任何筛选本事"的基准)
  C 预测值             模型预测值从高到低
  D 预测值 + 每板块 1 只  同上,但同一个申万一级行业最多同时持有 1 只
  E 预测值 + 每板块 2 只  同上,最多 2 只
  F 板块信号多的优先     当天同板块同类信号数多的先买(板块效应),同板块内按预测值
  G 板块涨幅高的优先     当天板块涨幅高的先买,再按预测值
  H 只做有板块效应的     当天同板块同类信号 ≥ 3 只的才买,按预测值排
另外看仓位:每只 20% 最多 5 只(定稿规格) / 每只 10% 最多 10 只。

怎么判断一条规则是真的好,而不是碰巧:
  1. 和随机比:累计收益要高于随机 200 次里的 90% 分位
  2. 稳不稳:把选中的交易随机去掉 2%,重复 30 次,看账户累计的波动范围。范围窄才可信
  3. 四个候选里方向要一致

输出: docs/research/round23_account_selection.json
用法: python -m research.round23_account_selection
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from pipeline import config as C
from research import round20_exit_study as r20
from research.round12_two_board_confirm import COST
from research.round18_bottom_model import PARAMS, build_trades
from research.round19_bottom_model_robust import walk

r20.K = 61
CANDS = {"B20 一律拿 20 天": ("无", "无", "无", "无", 20), "B10 一律拿 10 天": ("无", "无", "无", "无", 10),
         "M5 破 5 或放量阴+分批止盈": ("无", "放量阴线", "破 5 日线", "+20%/+30% 各卖三分之一", 60),
         "M10 破 10 或放量阴": ("无", "放量阴线", "破 10 日线", "无", 60)}


def account(tr: pd.DataFrame, cal_idx: dict, n_days: int, pct: float, slots: int, cap: int | None = None) -> dict:
    """tr 已经按"先买谁"排好序(同一天内靠前的先买)。返回账户结果。"""
    buy_i = tr["buy_date"].map(cal_idx).to_numpy()
    sell_i = tr["sell_date"].map(cal_idx).to_numpy()
    ret, code, sec = tr["ret"].to_numpy(), tr["code"].to_numpy(), tr["l1"].to_numpy()
    by_day: dict[int, list[int]] = {}
    for j, b in enumerate(buy_i):
        by_day.setdefault(int(b), []).append(j)
    cash, pos, curve, taken, rets, held = 1.0, [], np.empty(n_days), 0, [], 0
    for d in range(n_days):
        for p in [p for p in pos if p[0] == d]:
            cash += p[1] * (1 + p[2] - COST)
            pos.remove(p)
        eq = cash + sum(p[1] for p in pos)
        for j in by_day.get(d, ()):
            if len(pos) >= slots:
                break
            if any(p[3] == code[j] for p in pos) or (cap is not None and sum(p[4] == sec[j] for p in pos) >= cap):
                continue
            stake = min(pct * eq, cash)
            if stake <= 0:
                break
            cash -= stake
            pos.append((int(sell_i[j]), stake, ret[j], code[j], sec[j]))
            taken += 1
            rets.append(ret[j])
        curve[d] = cash + sum(p[1] for p in pos)
        held += len(pos)
    return {"held": held / n_days, "cum": (curve[-1] - 1) * 100, "dd": float((curve / np.maximum.accumulate(curve) - 1).min() * 100), "n": taken,
            "avg": (np.mean(rets) - COST) * 100 if rets else np.nan, "curve": curve}


def order(g: pd.DataFrame, rule: str, rng=None) -> tuple[pd.DataFrame, int | None]:
    if rule == "A":
        return g.sort_values(["buy_date", "code"]), None
    if rule == "B":
        return g.assign(_r=rng.random(len(g))).sort_values(["buy_date", "_r"]), None
    if rule in ("C", "D", "E"):
        return g.sort_values(["buy_date", "pred"], ascending=[True, False]), {"C": None, "D": 1, "E": 2}[rule]
    if rule == "F":
        return g.sort_values(["buy_date", "sec_events", "pred"], ascending=[True, False, False]), None
    if rule == "G":
        return g.sort_values(["buy_date", "sec_ret1", "pred"], ascending=[True, False, False]), None
    if rule == "H":
        return g[g["sec_events"] >= 3].sort_values(["buy_date", "pred"], ascending=[True, False]), None
    raise ValueError(rule)


RULES = {"A": "A 代码顺序", "C": "C 预测值", "D": "D 预测值+每板块 1 只", "E": "E 预测值+每板块 2 只", "F": "F 板块信号多的优先",
         "G": "G 板块涨幅高的优先", "H": "H 只做有板块效应的"}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_colwidth", 30)
    r, cal, _ = build_trades()
    T = r[r["exit"].str.startswith("C")].reset_index(drop=True)
    P = r20.load_paths(T)
    keep = P["ok"]
    T = T[keep].reset_index(drop=True)
    P = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in P.items()}
    S = r20.Sim(P)
    cal19 = [d for d in cal if d.year >= 2019]
    cal_idx = {d: i for i, d in enumerate(cal19)}
    years = np.array([d.year for d in cal19])
    rng = np.random.default_rng(0)
    out = {}

    def yearly(curve):
        res, prev = {}, 1.0
        for y in (2019, 2020, 2021, 2022):
            last = curve[years == y][-1]
            res[str(y)] = round((last / prev - 1) * 100, 1)
            prev = last
        return res

    for cname, key in CANDS.items():
        ret, day = S.run(*key)
        d = T.assign(ret=ret, sell_date=P["dates"][S.rows, day].astype("datetime64[ns]"))
        w = walk(d, r20.STOCK_FEATS, PARAMS)
        g = w[w["q90"] & w["sell_date"].isin(cal_idx) & w["buy_date"].isin(cal_idx)].copy()
        per_day = g.groupby("buy_date").size()
        print(f"\n\n================ {cname} ================")
        print(f"选中 {len(g)} 笔,每笔净收益 {(g['ret'].mean() - COST) * 100:.2f}%。有信号的 {len(per_day)} 天里,当天超过 5 只的占 {(per_day > 5).mean() * 100:.0f}%,"
              f"最多一天 {per_day.max()} 只;一半的信号集中在 {int((per_day.sort_values(ascending=False).cumsum() <= len(g) / 2).sum()) + 1} 天里")
        res = {}
        for cfg, (pct, slots) in {"每只 20%、最多 5 只": (0.20, 5), "每只 10%、最多 10 只": (0.10, 10)}.items():
            rand = [account(*order(g, "B", rng)[:1], cal_idx, len(cal19), pct, slots) for _ in range(200)]
            rc = np.array([x["cum"] for x in rand])
            rows = [{"规则": "B 随机(200 次)", "累计%": round(float(np.median(rc)), 1), "回撤%": round(float(np.median([x["dd"] for x in rand])), 1),
                     "成交笔数": int(np.median([x["n"] for x in rand])), "成交的每笔净收益%": round(float(np.median([x["avg"] for x in rand])), 2),
                     "去掉 2% 后的范围": f"{np.percentile(rc, 10):.0f} 到 {np.percentile(rc, 90):.0f}(随机本身的一成到九成)", "赚钱年数": None}]
            p90 = float(np.percentile(rc, 90))
            for rk, rn in RULES.items():
                gg, cap = order(g, rk)
                a = account(gg, cal_idx, len(cal19), pct, slots, cap)
                pert = []
                for _ in range(30):
                    sub = gg[rng.random(len(gg)) >= 0.02]
                    pert.append(account(sub, cal_idx, len(cal19), pct, slots, cap)["cum"])
                yr = yearly(a["curve"])
                rows.append({"规则": rn, "累计%": round(a["cum"], 1), "回撤%": round(a["dd"], 1), "成交笔数": a["n"], "成交的每笔净收益%": round(a["avg"], 2),
                             "去掉 2% 后的范围": f"{np.percentile(pert, 10):.0f} 到 {np.percentile(pert, 90):.0f}",
                             "赚钱年数": sum(v > 0 for v in yr.values()), **yr, "高于随机九成": "是" if a["cum"] > p90 else "否"})
            t = pd.DataFrame(rows)
            print(f"\n仓位:{cfg}")
            print(t.to_string(index=False))
            res[cfg] = rows
        out[cname] = res

    (C.ROOT / "docs" / "research" / "round23_account_selection.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
