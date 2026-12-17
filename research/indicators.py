"""第 2 步:逐个检验指标(只用测算期 2016 至 2022 年)。

对每个指标:把样本按指标值从小到大分成 5 组,看各组的
  - 连板率:次日收盘仍涨停的比例(成绩单上的"命中")
  - 可买比例:次日开盘没有直接涨停
  - 可买样本的收益:次日开盘买、再下一日开盘卖(未扣费用)
并逐年重复一遍,看最高组和最低组的差距方向是否稳定。

结论规则(事先定好,不看结果再调):
  有用     连板率的高低组差距 ≥ 3 个百分点,且 7 年里至少 6 年方向相同
  没用     差距 < 1.5 个百分点,或 7 年里方向相同的不超过 4 年
  不确定   其余情况

输出: docs/research/indicators.json,并打印表格。
用法: python -m research.indicators
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from pipeline.config import RESEARCH_START, ROOT
from pipeline.db import connect

NUMERIC = {
    # 市场情绪层
    "n_up": "涨停家数", "n_down": "跌停家数", "max_streak": "最高连板数", "prev_up_ret": "昨日涨停股今日平均收益",
    "prev_up_cont": "昨日涨停股今日连板率", "broken_ratio": "炸板比例", "n_streak2": "连板家数", "adv_ratio": "上涨家数占比",
    # 板块层
    "sec_n_up": "板块当日涨停家数", "sec_up_share": "板块涨停占比", "sec_ret5": "板块近 5 日涨幅", "sec_ret20": "板块近 20 日涨幅",
    "l2_n_up": "二级行业当日涨停家数",
    # 个股层
    "streak": "连板数", "turnover": "换手率", "turn_ratio": "换手率放大倍数", "float_mv": "流通市值",
    "ret5": "近 5 日涨幅", "ret10": "近 10 日涨幅", "ret20": "近 20 日涨幅", "ret60": "近 60 日涨幅",
    "amt_ratio": "成交额放大倍数", "amplitude": "当日振幅", "ups20": "近 20 日涨停次数", "brokens20": "近 20 日炸板次数",
    "close": "股价",
    # ===== 第二轮挖的因子 =====
    # 身位
    "gap_to_top": "离全市场最高板差几板", "n_tier": "同高度有几只", "n_higher": "上面压着几只", "promo_rate": "本高度今日晋级率",
    # 卡位(日线近似)
    "seal_rank_tier": "同高度里封板强度排名(0 最强)", "seal_rank_mkt": "全市场封板强度排名(0 最强)",
    # 板块接力
    "sec_max_streak": "板块龙头的连板数", "gap_to_sec_top": "离板块龙头差几板", "sec_n_same": "板块内同高度有几只",
    "sec_n_up_prev": "板块昨日涨停家数", "sec_n_up_chg": "板块涨停家数比昨天多几只", "sec_up_days5": "板块近 5 天有几天涨停 ≥ 3 只",
    "l2_max_streak": "二级行业龙头的连板数",
    # 形态
    "gap_open": "当天开盘涨幅", "low_ret": "当天最低点涨幅", "pos250": "离一年高点的位置", "pos60": "离 60 日高点的位置",
    "ups250": "一年内涨停次数", "peak20": "近 20 天到过的最高板", "turn_vs_prev": "换手率比昨天", "ups10_other": "近 10 天其他涨停次数",
    # 高位亏钱效应与节奏
    "top_prev_ret": "昨日最高板今日收益", "top_prev_cont": "昨日最高板今日是否晋级", "n_up_ratio5": "涨停家数比前 5 天均值",
    "max_streak_chg": "最高板比昨天变化", "prev_up_ret_ma3": "昨日涨停股收益的 3 日均值",
}
BOOLEAN = {"is_one_word": "一字板", "open_at_limit": "开盘即涨停", "is_mkt_top": "全市场最高板", "is_sec_top": "板块内最高板",
           "is_sole_tier": "本高度独苗", "is_rebound": "断板后再涨停(反包)", "sec_leader_adv": "板块龙头今日晋级",
           "is_follower": "板块有 3 板以上龙头、自己是低位跟风", "is_l2_top": "二级行业内最高板"}
LAYER = {**{k: "市场情绪" for k in ("n_up", "n_down", "max_streak", "prev_up_ret", "prev_up_cont", "broken_ratio", "n_streak2", "adv_ratio",
                                 "top_prev_ret", "top_prev_cont", "n_up_ratio5", "max_streak_chg", "prev_up_ret_ma3")},
         **{k: "板块" for k in ("sec_n_up", "sec_up_share", "sec_ret5", "sec_ret20", "l2_n_up", "sec_max_streak", "sec_n_up_prev",
                              "sec_n_up_chg", "sec_up_days5", "l2_max_streak", "sec_leader_adv")}}


def verdict_ret(spread: float, same_sign_years: int, n_years: int) -> str:
    """收益口径的结论(同样是事先定的):高低组的可买样本收益差 ≥ 0.5 个百分点,且至少 n-1 年同向。"""
    if abs(spread) >= 0.5 and same_sign_years >= n_years - 1:
        return "有用"
    if abs(spread) < 0.25 or same_sign_years <= 4:
        return "没用"
    return "不确定"


def load() -> pd.DataFrame:
    con = connect()
    df = con.execute(f"select * from features where date >= date '{RESEARCH_START}' and hit is not null").df()
    con.close()
    df["year"] = pd.to_datetime(df["date"]).dt.year
    df["hit"] = df["hit"].astype(float)
    df["buyable"] = (~df["n1_open_at_limit"].astype(bool)).astype(float)
    return df


def group_stats(df: pd.DataFrame, g: pd.Series) -> pd.DataFrame:
    buy = df[df["buyable"] == 1]
    out = pd.DataFrame({
        "样本数": df.groupby(g, observed=True).size(),
        "连板率%": df.groupby(g, observed=True)["hit"].mean() * 100,
        "可买比例%": df.groupby(g, observed=True)["buyable"].mean() * 100,
        "可买样本连板率%": buy.groupby(g[buy.index], observed=True)["hit"].mean() * 100,
        "可买样本收益%": buy.groupby(g[buy.index], observed=True)["ret_open_open"].mean() * 100,
    })
    return out.round(2)


def verdict(spread: float, same_sign_years: int, n_years: int) -> str:
    if abs(spread) >= 3 and same_sign_years >= n_years - 1:
        return "有用"
    if abs(spread) < 1.5 or same_sign_years <= 4:
        return "没用"
    return "不确定"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    df = load()
    years = sorted(df["year"].unique())
    buy = df[df["buyable"] == 1]
    base = {
        "样本数": int(len(df)), "交易日": int(df["date"].nunique()),
        "连板率%": round(df["hit"].mean() * 100, 2), "可买比例%": round(df["buyable"].mean() * 100, 2),
        "可买样本连板率%": round(buy["hit"].mean() * 100, 2), "可买样本收益%": round(buy["ret_open_open"].mean() * 100, 3),
    }
    print("基准:", base)
    by_year = group_stats(df, df["year"])
    print(by_year.to_string())

    results, rows = {}, []
    for col, name in {**NUMERIC, **BOOLEAN}.items():
        if col in BOOLEAN:
            g = df[col].map({False: "否", True: "是"})  # 没有行业的股票 is_sec_top 为空,不参与
            lo, hi = "否", "是"
        else:
            if df[col].nunique() <= 6:
                g = df[col]
            else:
                g = pd.qcut(df[col], 5, duplicates="drop")
            cats = sorted(g.dropna().unique())
            lo, hi = cats[0], cats[-1]
        st = group_stats(df, g)
        spread = float(st.loc[hi, "连板率%"] - st.loc[lo, "连板率%"])
        spread_buy = float(st.loc[hi, "可买样本连板率%"] - st.loc[lo, "可买样本连板率%"])
        spread_ret = float(st.loc[hi, "可买样本收益%"] - st.loc[lo, "可买样本收益%"])
        ys, ys_ret = [], []
        for y in years:
            d = df[df["year"] == y]
            gy = g[d.index]
            h = d.groupby(gy, observed=True)["hit"].mean() * 100
            if lo in h.index and hi in h.index:
                ys.append(float(h[hi] - h[lo]))
            b = d[d["buyable"] == 1]
            r = b.groupby(g[b.index], observed=True)["ret_open_open"].mean() * 100
            if lo in r.index and hi in r.index:
                ys_ret.append(float(r[hi] - r[lo]))
        same = sum(1 for v in ys if np.sign(v) == np.sign(spread))
        same_ret = sum(1 for v in ys_ret if np.sign(v) == np.sign(spread_ret))
        v = verdict(spread, same, len(ys))
        layer = LAYER.get(col, "个股")
        rows.append({"层": layer, "指标": name, "列": col, "高低组连板率差": round(spread, 2), "同向年数": f"{same}/{len(ys)}",
                     "可买样本连板率差": round(spread_buy, 2), "可买样本收益差": round(spread_ret, 2),
                     "收益同向年数": f"{same_ret}/{len(ys_ret)}", "结论": v,
                     "收益结论": verdict_ret(spread_ret, same_ret, len(ys_ret))})
        results[col] = {"name": name, "layer": layer, "groups": {str(k): r for k, r in st.to_dict("index").items()},
                        "spread_hit": spread, "spread_hit_by_year": dict(zip(map(int, years), ys)),
                        "spread_ret": spread_ret, "spread_ret_by_year": dict(zip(map(int, years), ys_ret)), "verdict": v}
        print(f"\n== {layer} / {name} ({col}) → {v}")
        print(st.to_string())

    summary = pd.DataFrame(rows)
    print("\n" + summary.to_string(index=False))
    out = ROOT / "docs" / "research"
    out.mkdir(parents=True, exist_ok=True)
    (out / "indicators.json").write_text(json.dumps(
        {"period": "2016-2022", "baseline": base, "by_year": {int(k): v for k, v in by_year.to_dict("index").items()},
         "summary": rows, "detail": results}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n已写入", out / "indicators.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
