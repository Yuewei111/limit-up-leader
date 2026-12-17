"""第 2 步第六轮:预测"明天谁会涨停",在它涨停之前买。(只用测算期)

前五轮的候选都是"今天已经涨停的股票"。这一轮的候选是全部主板股票(每天约三千只):
  今天收盘后给每只股票算一个"明天收盘涨停"的概率,明天开盘买概率最高的几只。
  今天没涨停的股票,明天开盘一般都买得到,这就绕开了"好票买不到"的问题。

检验方法同前:逐年滚动(检验 2019 至 2022 年,每年只用之前的数据训练)。
训练时未涨停的样本只随机取 20%(并相应加权),为了省内存;检验时用全部样本。

输出: docs/research/round6_predict_limit_up.json
用法: python -m research.round6_predict_limit_up(要先跑 pipeline.features_all)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from pipeline import config as C
from pipeline import sim
from pipeline.db import connect
from research.models import ROUND_TRIP_COST, TEST_YEARS

FEATS = ["is_limit_up", "is_broken", "streak", "ret1", "high_ret", "gap_open", "amplitude", "close_pos", "ret3", "ret5", "ret20",
         "ret60", "pos60", "pos250", "amt_ratio", "turn_ratio", "turnover", "float_mv", "vol20", "ups5", "ups20", "ups250",
         "brokens20", "peak20", "close", "sec_n_up", "sec_up_share", "sec_ret1", "sec_ret5", "sec_ret20", "sec_max_streak",
         "sec_up_days5", "sec_n_up_chg", "sec_leader_adv", "ret1_vs_sec", "n_up", "n_down", "max_streak", "prev_up_cont",
         "prev_up_ret", "mkt_ret", "broken_ratio", "n_streak2"]
PARAMS = dict(max_depth=5, learning_rate=0.05, max_iter=300, min_samples_leaf=500, l2_regularization=1.0, random_state=0)
NEG_KEEP = 0.2
TOP_N = C.MAX_PICKS


def stats(name: str, d: pd.DataFrame) -> dict:
    b = d[d["buyable"]]
    r = {"名单": name, "只数": int(len(d)), "次日涨停比例%": round(d["hit"].mean() * 100, 2),
         "可买比例%": round(d["buyable"].mean() * 100, 1),
         "可买样本涨停比例%": round(b["hit"].mean() * 100, 2),
         "次日开盘涨幅%": round(b["n1_open_gap"].mean() * 100, 2),
         "一天口径净收益%": round((b["ret_open_open"].mean() - ROUND_TRIP_COST) * 100, 2),
         "持有口径净收益%": round((b["ret_hold"].mean() - ROUND_TRIP_COST) * 100, 2),
         "赚钱比例%": round((b["ret_hold"] > ROUND_TRIP_COST).mean() * 100, 1)}
    for y in TEST_YEARS:
        r[str(y)] = round((b[b["year"] == y]["ret_hold"].mean() - ROUND_TRIP_COST) * 100, 2)
    return r


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 320)
    con = connect()
    cols = ", ".join(f"cast({c} as float) as {c}" for c in FEATS)
    df = con.execute(f"""
        select date, code, {cols}, cast(hit as int) as hit, not n1_open_at_limit as buyable,
               cast(n1_open_gap as float) as n1_open_gap, cast(ret_open_open as float) as ret_open_open,
               cast(ret_hold as float) as ret_hold, cast(amount as float) as amount
        from candidates where date >= date '{C.RESEARCH_START}' and hit is not null and ret_hold is not null
    """).df()
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year.astype("int16")
    print(f"样本 {len(df):,} 行,次日涨停 {df['hit'].mean() * 100:.2f}%")
    rng = np.random.default_rng(0)
    keep = (df["hit"] == 1) | (rng.random(len(df)) < NEG_KEEP)

    parts, aucs = [], []
    for y in TEST_YEARS:
        tr = df[(df["year"] < y) & keep]
        te = df[df["year"] == y].copy()
        wgt = np.where(tr["hit"] == 1, 1.0, 1.0 / NEG_KEEP)
        m = HistGradientBoostingClassifier(**PARAMS).fit(tr[FEATS].to_numpy(), tr["hit"].to_numpy(), sample_weight=wgt)
        te["p"] = m.predict_proba(te[FEATS].to_numpy())[:, 1]
        nl = te[te["is_limit_up"] == 0]
        aucs.append({"年": y, "训练样本": len(tr), "检验样本": len(te), "AUC(全部股票)": round(roc_auc_score(te["hit"], te["p"]), 4),
                     "AUC(今天未涨停的)": round(roc_auc_score(nl["hit"], nl["p"]), 4)})
        parts.append(te[["date", "code", "year", "p", "hit", "buyable", "n1_open_gap", "ret_open_open", "ret_hold",
                         "is_limit_up", "is_broken", "streak", "ret1", "amount"]])
        del tr, te, m
    t = pd.concat(parts, ignore_index=True)
    del df
    t.to_parquet(C.DATA / "research_preds_round6.parquet", index=False)
    print(pd.DataFrame(aucs).to_string(index=False))
    out = {"auc": aucs}

    base = {"全部股票次日涨停比例%": round(t["hit"].mean() * 100, 2),
            "今天未涨停的股票次日涨停比例%": round(t[t.is_limit_up == 0]["hit"].mean() * 100, 2),
            "今天已涨停的股票次日涨停比例%": round(t[t.is_limit_up == 1]["hit"].mean() * 100, 2)}
    print("\n基准:", base)
    out["baseline"] = base

    print("\n一、今天未涨停的股票,按预测概率分组")
    nl = t[t["is_limit_up"] == 0]
    q = nl.groupby("date")["p"].rank(pct=True, ascending=False)  # 每天内部排位
    rows = []
    for lab, lo, hi in (("后 90%", .10, 1.0), ("前 10% 到 5%", .05, .10), ("前 5% 到 2%", .02, .05), ("前 2% 到 1%", .01, .02),
                        ("前 1% 到 0.3%", .003, .01), ("前 0.3%(每天约 10 只)", 0, .003)):
        rows.append(stats(lab, nl[(q > lo) & (q <= hi)]))
    print(pd.DataFrame(rows).to_string(index=False))
    out["non_limit_buckets"] = rows

    print("\n二、每天概率最高的 5 只")
    def top(d: pd.DataFrame, n: int = TOP_N) -> pd.DataFrame:
        d = d.sort_values(["date", "p", "amount"], ascending=[True, False, False]).groupby("date").head(n).copy()
        d["rank"] = d.groupby("date").cumcount() + 1
        return d
    picks = {"全部股票里选(含今天已涨停的)": top(t), "只在今天未涨停的股票里选": top(nl),
             "只在今天未涨停且未炸板的里选": top(nl[nl["is_broken"] == 0]),
             "只在今天未涨停、涨幅 < 5% 的里选": top(nl[nl["ret1"] < 0.05])}
    rows = [stats(k, p) for k, p in picks.items()]
    print(pd.DataFrame(rows).to_string(index=False))
    out["top5"] = rows

    print("\n三、模拟账户(2019 至 2022,连板不破一直拿,不设情绪开关)")
    con = connect()
    codes = sorted(set().union(*[set(p["code"]) for p in picks.values()]))
    bars = con.execute(f"""
        select date, code, open, close, hfq_factor, limit_c, is_limit_up, open_at_limit, open_at_down
        from bars where date >= date '{TEST_YEARS[0]}-01-01' and code in (select unnest(?))
    """, [codes]).df()
    cal = [pd.Timestamp(d) for (d,) in con.execute(
        f"select date from market where date >= date '{TEST_YEARS[0]}-01-01' order by date").fetchall()]
    con.close()
    bars["date"] = pd.to_datetime(bars["date"])
    sims = []
    for k, p in picks.items():
        daily, trades = sim.run(p[["date", "code", "rank"]], bars, cal, None, use_gate=False)
        s = sim.summarize(daily, trades)
        yr = daily.assign(y=daily["date"].dt.year).groupby("y")["equity"].agg(["first", "last"])
        prev = [C.INITIAL_CASH] + yr["last"].tolist()[:-1]
        s.update({f"{y}年%": round((yr.loc[y, "last"] / p0 - 1) * 100, 1) for y, p0 in zip(yr.index, prev)})
        sims.append({"名单": k, **s})
    print(pd.DataFrame(sims).to_string(index=False))
    out["sim"] = sims

    (C.ROOT / "docs" / "research" / "round6_predict_limit_up.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
