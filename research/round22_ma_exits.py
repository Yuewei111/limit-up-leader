"""第 2 步第二十二轮:均线止损的各种版本,各自训练一个候选模型。(只用测算期 2016 至 2022 年)

用户想保留"破 5 日线清仓",或者改成"破 10 日线 / 放量阴线清仓",并让先试试破 10、20、30、60 日线。
这一轮把这些卖法各自当标签,各训练一个模型(只用个股和板块指标,参数不变,逐年滚动 2019 至 2022),全部列出来。

卖法(哪个条件先到按哪个卖;买入当天不能卖;收盘封死跌停顺延;最长拿 60 个交易日):
  破 N 日线            收盘价跌破 N 日均线,当天尾盘清仓。N = 5、10、20、30、60
  破 N 日线或放量阴线  同上,另加:出现放量阴线(量 ≥ 前 5 天均量 1.5 倍、收盘低于开盘且下跌)也清仓
  再加分批止盈         同上,另加:+20%、+30% 各卖三分之一
对照:一律拿 10 天、一律拿 20 天(不止损)。

为了能拿满 60 天,这一轮要求买入后有 60 天行情,所以 2022 年 10 月以后买入的交易不在样本里,笔数比前几轮少。

输出: docs/research/round22_ma_exits.json
用法: python -m research.round22_ma_exits
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from pipeline import config as C
from research import round20_exit_study as r20
from research.round12_two_board_confirm import COST, portfolio
from research.round18_bottom_model import PARAMS, build_trades
from research.round19_bottom_model_robust import walk

r20.K = 61  # 买入日 + 60 天
MAXH = 60
NS = (5, 10, 20, 30, 60)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_colwidth", 34)
    r, cal, _ = build_trades()
    T = r[r["exit"].str.startswith("C")].reset_index(drop=True)
    P = r20.load_paths(T)
    keep = P["ok"]
    T = T[keep].reset_index(drop=True)
    P = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in P.items()}
    S = r20.Sim(P)
    year = T["year"].to_numpy()
    early, late = year < r20.SPLIT, year >= r20.SPLIT
    print(f"交易 {len(T)} 笔(2016 至 2018 年 {int(early.sum())} 笔,2019 至 2022 年 {int(late.sum())} 笔)")

    exits = {"一律拿 10 天": ("无", "无", "无", "无", 10), "一律拿 20 天": ("无", "无", "无", "无", 20)}
    for n in NS:
        exits[f"破 {n} 日线"] = ("无", "无", f"破 {n} 日线", "无", MAXH)
    for n in NS:
        exits[f"破 {n} 日线或放量阴"] = ("无", "放量阴线", f"破 {n} 日线", "无", MAXH)
    for n in NS:
        exits[f"破 {n} 日线或放量阴 + 分批止盈"] = ("无", "放量阴线", f"破 {n} 日线", "+20%/+30% 各卖三分之一", MAXH)

    cal19 = [d for d in cal if d.year >= 2019]
    net = lambda x, mk: round(float((x[mk].mean() - COST) * 100), 2)  # noqa: E731
    rows = []
    for name, key in exits.items():
        ret, day = S.run(*key)
        d = T.assign(ret=ret, sell_date=P["dates"][S.rows, day].astype("datetime64[ns]"))
        w = walk(d, r20.STOCK_FEATS, PARAMS)
        row = {"卖法": name, "不筛选:前段%": net(ret, early), "不筛选:后段%": net(ret, late), "平均持有天数": round(float(day[late].mean()), 1),
               "排序相关": round(w["pred"].corr(w["ret"], method="spearman"), 3)}
        for q in (85, 90, 95):
            gq = w[w[f"q{q}"]]
            row[f"前{100 - q}%"] = round((gq["ret"].mean() - COST) * 100, 2) if len(gq) else None
        g10 = w[w["q90"]]
        ys = {str(y): round((gg["ret"].mean() - COST) * 100, 2) for y, gg in g10.groupby("year")}
        pf = portfolio(g10, cal19) if len(g10) else {}
        row |= {"笔数": len(g10), "胜率%": round((g10["ret"] > COST).mean() * 100, 1), "中位数%": round((g10["ret"].median() - COST) * 100, 2),
                "最差一笔%": round(g10["ret"].min() * 100, 1), "亏 10% 以上的占比%": round((g10["ret"] < -0.10).mean() * 100, 1),
                **ys, "为正年数": sum(v > 0 for v in ys.values()), "加0.2%滑点": round((g10["ret"].mean() - COST - 0.002) * 100, 2),
                "账户累计%": pf.get("累计%"), "账户回撤%": pf.get("最大回撤%"), "账户赚钱年数": pf.get("赚钱年数"),
                **{f"账户{k}": v for k, v in pf.items() if k.isdigit()}}
        rows.append(row)
        print(f"  完成:{name}")
    t = pd.DataFrame(rows)
    a = ["卖法", "不筛选:前段%", "不筛选:后段%", "平均持有天数", "排序相关", "前15%", "前10%", "前5%", "笔数", "胜率%", "中位数%", "最差一笔%", "亏 10% 以上的占比%"]
    b = ["卖法", "2019", "2020", "2021", "2022", "为正年数", "加0.2%滑点", "账户累计%", "账户回撤%", "账户赚钱年数", "账户2019", "账户2020", "账户2021", "账户2022"]
    print("\n一、每种卖法各训练一个模型。'不筛选'是全部交易都做;'前 x%'是过训练期门槛的交易的每笔净收益;其余各列都是前 10% 门槛:")
    print(t[a].to_string(index=False))
    print("\n二、前 10% 门槛的逐年每笔净收益,以及放进每只 20%、最多 5 只的账户:")
    print(t[b].to_string(index=False))

    (C.ROOT / "docs" / "research" / "round22_ma_exits.json").write_text(
        json.dumps({"trades": int(len(T)), "rows": rows}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
