"""把研究结果导出成网站用的 JSON(site/public/data/)。

网站是纯静态的,所有数字都来自这里导出的文件。只导出评分、统计结果和必要的个股信息,
不导出开高低收等原始行情(需求文档第 7 节)。

目前导出的范围:测算期内逐年滚动的样本外预测(2019 至 2022 年),来自 research.models 的输出。
回测期和上线后的数据等第 3 步、第 5 步完成后再接进来;每条记录都带 period 字段,网站按它上色。

输出:
  meta.json             日期列表、版本、更新时间、分段说明
  days/YYYY-MM-DD.json  每个交易日一份:情绪、关键数字、全部涨停股的评分、当日名单、昨日名单的结果
  scoreboard.json       模型成绩单
  account.json          模拟账户、理论收益线、沪深 300

用法: python -m pipeline.export_site(要先跑 research.models)
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from pipeline import config as C
from pipeline import sim, theory
from pipeline.db import connect
from pipeline.score_rule import RuleScorer
from pipeline.sentiment import COMPONENTS, add_sentiment

OUT = C.ROOT / "site" / "public" / "data"
RES = C.ROOT / "docs" / "research"
VERSIONS = ["rule", "ml"]

# 申万一级行业:代码前两位 → (中文, 英文)。新旧两套代码体系都列上。
SECTORS = {
    "11": ("农林牧渔", "Agriculture"), "21": ("采掘", "Mining"), "22": ("基础化工", "Chemicals"), "23": ("钢铁", "Steel"),
    "24": ("有色金属", "Non-ferrous Metals"), "26": ("建筑建材", "Construction & Materials"), "27": ("电子", "Electronics"),
    "28": ("汽车", "Automobiles"), "33": ("家用电器", "Home Appliances"), "34": ("食品饮料", "Food & Beverage"),
    "35": ("纺织服饰", "Textiles & Apparel"), "36": ("轻工制造", "Light Manufacturing"), "37": ("医药生物", "Healthcare"),
    "41": ("公用事业", "Utilities"), "42": ("交通运输", "Transportation"), "43": ("房地产", "Real Estate"),
    "44": ("金融服务", "Financials"), "45": ("商贸零售", "Retail"), "46": ("社会服务", "Consumer Services"),
    "48": ("银行", "Banks"), "49": ("非银金融", "Non-bank Financials"), "51": ("综合", "Conglomerates"),
    "61": ("建筑材料", "Building Materials"), "62": ("建筑装饰", "Construction"), "63": ("电力设备", "Electrical Equipment"),
    "64": ("机械设备", "Machinery"), "65": ("国防军工", "Defense"), "71": ("计算机", "Computers"), "72": ("传媒", "Media"),
    "73": ("通信", "Telecom"), "74": ("煤炭", "Coal"), "75": ("石油石化", "Oil & Gas"), "76": ("环保", "Environmental"),
    "77": ("美容护理", "Beauty & Personal Care"),
}
# 规则打分版各指标的名称,用于"为什么排在这个位置"
INDICATORS = {
    "streak": ("连板数", "Streak length"), "ret5": ("近 5 日涨幅", "5-day return"), "ret20": ("近 20 日涨幅", "20-day return"),
    "ret60": ("近 60 日涨幅", "60-day return"), "ups20": ("近 20 日涨停次数", "Limit-ups in 20 days"),
    "turnover": ("换手率", "Turnover"), "turn_ratio": ("换手率放大倍数", "Turnover vs 5-day avg"),
    "amt_ratio": ("成交额放大倍数", "Volume vs 5-day avg"), "amplitude": ("当日振幅", "Intraday range"),
    "float_mv": ("流通市值", "Float market cap"), "max_streak": ("全市场最高连板数", "Market's longest streak"),
    "n_streak2": ("全市场连板家数", "Stocks on a streak"), "prev_up_cont": ("昨日涨停股今日连板率", "Yesterday's continuation rate"),
    "sec_ret5": ("板块近 5 日涨幅", "Sector 5-day return"), "is_one_word": ("一字板", "Locked at limit all day"),
    "open_at_limit": ("开盘即涨停", "Opened at limit"), "is_mkt_top": ("全市场最高板", "Longest streak in market"),
}


def clean(o):
    """把 NaN、numpy 类型、时间戳变成 JSON 能写的东西。"""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if (math.isnan(o) or math.isinf(o)) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return str(o)[:10]
    return o


def dump(path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def r(x, n=2):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def holdout_runs() -> int:
    """连板模型回测期跑过几次,以运行记录为准(docs/holdout/RUN_LOG.json)。"""
    p = C.ROOT / "docs" / "holdout" / "RUN_LOG.json"
    return len(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    t = pd.read_parquet(C.DATA / "research_preds.parquet")
    t["date"] = pd.to_datetime(t["date"])
    con = connect()
    names = dict(con.execute("select code, name from stocks").fetchall())
    market = add_sentiment(con.execute("select * from market order by date").df())
    train = con.execute(f"select * from features where date >= date '{C.RESEARCH_START}' and hit is not null").df()
    con.close()
    market["date"] = pd.to_datetime(market["date"])
    train["date"] = pd.to_datetime(train["date"])
    train["hit"] = train["hit"].astype(int)

    unknown = sorted(set(t["l1"].dropna()) - set(SECTORS))
    if unknown:
        print("没有名称的行业代码:", unknown)

    # 规则版的指标得分明细:和 research.models 一样逐年滚动拟合
    det = []
    for y in sorted(t["date"].dt.year.unique()):
        te = t[t["date"].dt.year == y]
        d = RuleScorer().fit(train[train["date"].dt.year < y]).detail(te).round(1)
        d.index = te.index
        det.append(d)
    det = pd.concat(det).loc[t.index]
    ind_cols = list(det.columns)

    t["name"] = t["code"].map(names).fillna("")
    t["n1_pct"] = (1 + t["n1_open_gap_raw"]) * (1 + t["n1_ret_open_close"]) - 1  # 次日涨跌幅(相对当天收盘)
    for k in VERSIONS:
        col = f"s_{k}"
        ok = t[t[col] >= C.MIN_SCORE].sort_values(["date", col, "amount"], ascending=[True, False, False])
        top = ok.groupby("date").head(C.MAX_PICKS)
        t[f"rank_{k}"] = 0
        t.loc[top.index, f"rank_{k}"] = top.groupby("date").cumcount() + 1

    dates = sorted(t["date"].unique())
    mk = market.set_index("date")
    period = "research"

    # ---------- 每日文件 ----------
    prev_picks = None
    for d in dates:
        g = t[t["date"] == d].sort_values("s_ml", ascending=False)
        m = mk.loc[d]
        trail = market[market["date"] <= d].tail(20)
        sec_cnt = g["l1"].value_counts()
        stocks = []
        for i, row in g.iterrows():
            stocks.append({
                "c": row["code"], "n": row["name"], "sec": row["l1"], "st": int(row["streak"]),
                "ow": bool(row["is_one_word"]), "to": r(row["turnover"], 1), "mv": r(row["float_mv"] / 1e8, 1),
                "s": {"rule": int(row["s_rule"]), "ml": int(row["s_ml"])}, "p": r(row["p_ml"], 3),
                "rk": {"rule": int(row["rank_rule"]), "ml": int(row["rank_ml"])},
                "d": [r(v, 1) for v in det.loc[i].tolist()],
            })
        picks = {k: g[g[f"rank_{k}"] > 0].sort_values(f"rank_{k}")["code"].tolist() for k in VERSIONS}
        day = {
            "date": d, "period": period,
            "sentiment": {"score": r(m["sentiment"], 1), "tier": m["tier"],
                          "parts": {c: r(m[f"pct_{c}"] * 100, 0) for c in COMPONENTS}},
            "trail": [[x, r(s, 1)] for x, s in zip(trail["date"], trail["sentiment"])],
            "kpi": {"n_up": int(m["n_up"]), "n_down": int(m["n_down"]), "broken_ratio": r(m["broken_ratio"] * 100, 1),
                    "max_streak": int(m["max_streak"]), "prev_up_ret": r(m["prev_up_ret"] * 100, 2)},
            "top_sectors": sec_cnt.head(3).index.tolist(),
            "stocks": stocks, "picks": picks, "prev": prev_picks,
        }
        dump(OUT / "days" / f"{str(d)[:10]}.json", day)
        prev_picks = {"date": d, **{k: [
            {"c": x["code"], "n": x["name"], "st": int(x["streak"]), "hit": bool(x["hit"]), "pct": r(x["n1_pct"] * 100, 2)}
            for _, x in g[g[f"rank_{k}"] > 0].sort_values(f"rank_{k}").iterrows()] for k in VERSIONS}}

    # ---------- 成绩单 ----------
    def grp(p: pd.DataFrame, by) -> list:
        return [{"k": str(key), "n": int(len(x)), "hit": r(x["hit"].mean() * 100, 1)} for key, x in p.groupby(by, observed=True)]

    board = {"baseline": {"all": r(t["hit"].mean() * 100, 1), "random5": r(t.groupby("date")["hit"].mean().mean() * 100, 1),
                          "n_all": int(len(t)), "days": len(dates)}, "versions": {}, "records": []}
    for k in VERSIONS:
        p = t[t[f"rank_{k}"] > 0]
        cum = p.sort_values("date").groupby("date")["hit"].agg(["sum", "size"]).cumsum()
        board["versions"][k] = {
            "n": int(len(p)), "hit": r(p["hit"].mean() * 100, 1), "days_with_picks": int(p["date"].nunique()),
            "by_streak": grp(p, p["streak"].clip(upper=3)), "by_tier": grp(p, "tier"), "by_year": grp(p, p["date"].dt.year),
            "by_period": [{"k": period, "n": int(len(p)), "hit": r(p["hit"].mean() * 100, 1)}],
            "cum": [[d, r(s / n * 100, 1)] for d, (s, n) in zip(cum.index, cum.to_numpy())][::5],
        }
    base_cum = t.sort_values("date").groupby("date")["hit"].agg(["sum", "size"]).cumsum()
    board["baseline"]["cum"] = [[d, r(s / n * 100, 1)] for d, (s, n) in zip(base_cum.index, base_cum.to_numpy())][::5]
    for d in dates[::-1]:
        g = t[t["date"] == d]
        board["records"].append({"d": d, "period": period, **{k: [
            [x["code"], x["name"], int(x["streak"]), int(x["hit"]), r(x["n1_pct"] * 100, 1)]
            for _, x in g[g[f"rank_{k}"] > 0].sort_values(f"rank_{k}").iterrows()] for k in VERSIONS}})
    dump(OUT / "scoreboard.json", board)

    # ---------- 模拟账户 ----------
    hs = pd.read_csv(C.DATA / "hs300.csv", parse_dates=["date"])
    hs = hs[(hs["date"] >= dates[0]) & (hs["date"] <= dates[-1])]
    acct = {"initial": C.INITIAL_CASH, "hs300": [[d, r(v / hs["close"].iloc[0], 4)] for d, v in zip(hs["date"], hs["close"])][::2],
            "versions": {}}
    for k in VERSIONS:
        daily = pd.read_csv(RES / f"sim_{k}_daily.csv", parse_dates=["date"])
        trades = pd.read_csv(RES / f"sim_{k}_trades.csv", dtype={"code": str})
        td = pd.read_csv(RES / f"theory_{k}_daily.csv", parse_dates=["date"])
        tl = []
        for _, x in trades.iterrows():
            tl.append([x["code"], names.get(x["code"], ""), str(x.get("signal_date"))[:10], str(x["buy_date"])[:10],
                       None if pd.isna(x.get("sell_date")) else str(x["sell_date"])[:10],
                       r(x.get("buy_price"), 2), r(x.get("sell_price"), 2),
                       None if pd.isna(x.get("ret")) else r(x["ret"] * 100, 2), x["status"],
                       "" if pd.isna(x.get("note")) else str(x["note"]).replace(" 00:00:00", "")])
        done = trades[trades["status"] == "已卖出"]
        fails = trades[trades["status"] == "买入失败"]
        acct["versions"][k] = {
            "curve": [[d, r(v / C.INITIAL_CASH, 4)] for d, v in zip(daily["date"], daily["equity"])][::2],
            "theory": [[d, r(v / C.INITIAL_CASH, 3)] for d, v in zip(td["date"], td["equity"])][::2],
            "stats": sim.summarize(daily, trades),
            "fail_reasons": fails["note"].value_counts().to_dict(),
            "n_trades": int(len(done)), "trades": tl[::-1][:1500],
        }
    dump(OUT / "account.json", acct)

    # ---------- 总览 ----------
    meta = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "dates": [str(d)[:10] for d in dates], "versions": VERSIONS, "default_version": "ml",
        "periods": {"research": [str(dates[0])[:10], str(dates[-1])[:10]], "holdout": None, "live": None},
        "holdout_runs": holdout_runs(), "min_score": C.MIN_SCORE, "max_picks": C.MAX_PICKS,
        "sectors": {k: {"zh": v[0], "en": v[1]} for k, v in SECTORS.items()},
        "indicators": [{"key": c, "zh": INDICATORS.get(c, (c, c))[0], "en": INDICATORS.get(c, (c, c))[1]} for c in ind_cols],
        "costs": {"commission": C.COMMISSION, "slippage": C.SLIPPAGE, "stamp_duty": C.STAMP_DUTY_NEW},
    }
    # "方法与局限"页的核心发现:同一份名单,按次日开盘买不买得到分两组(来自 research.round9_buy_point)
    f9 = RES / "round9_buy_point.json"
    if f9.exists():
        rows9 = [x for x in json.loads(f9.read_text(encoding="utf-8")) if x["名单"].startswith("机器学习版")]
        by9 = {x["分组"]: x for x in rows9}
        nb, ok = by9["第二天开盘即涨停(买不到)"], by9["第二天开盘买得到"]
        meta["finding"] = {
            "locked_share": nb["占比%"], "locked_more_boards": nb["之后又连了几板(平均)"], "locked_ret": nb["A 涨停当天收盘买%"],
            "open_share": ok["占比%"], "open_more_boards": ok["之后又连了几板(平均)"], "open_ret_from_close": ok["A 涨停当天收盘买%"],
            "open_gap": ok["其中:当晚到次日开盘%"], "open_ret_from_open": ok["B 第二天开盘买%"],
        }
    dump(OUT / "meta.json", meta)
    size = sum(p.stat().st_size for p in OUT.rglob("*.json")) / 1e6
    print(f"已导出 {len(dates)} 个交易日,共 {size:.1f} MB → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
