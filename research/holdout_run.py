"""第 3 步:回测期验证(2023 年至 2026 年 10 月)。只能跑一次。

读取定稿的两个模型(models/ 下),在回测期上逐日出名单,对照结果,输出回测报告。
- 模型、名单规则、交易规则都不在这里调整;这里只是把定稿的东西原样套到没见过的数据上。
- 跑过一次就会留下 docs/holdout/RUN_LOG.json。再跑会被拒绝,除非加 --rerun 并写明原因;
  每次重跑都会记进 RUN_LOG.json,网站上要如实写"回测期一共看过几次"。

用法:
  python -m research.holdout_run --confirm
  python -m research.holdout_run --confirm --rerun "原因"
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

import pandas as pd

from pipeline import config as C
from pipeline import sim, theory
from pipeline.db import connect
from pipeline.sentiment import add_sentiment
from pipeline.train_final import MODELS, load_models

OUT = C.ROOT / "docs" / "holdout"
LOG = OUT / "RUN_LOG.json"


def pick(df: pd.DataFrame, col: str) -> pd.DataFrame:
    d = df[df[col] >= C.MIN_SCORE].sort_values(["date", col, "amount"], ascending=[True, False, False])
    d = d.groupby("date").head(C.MAX_PICKS).copy()
    d["rank"] = d.groupby("date").cumcount() + 1
    return d


def hit_table(p: pd.DataFrame, by) -> list[dict]:
    return [{"分组": str(k), "只数": int(len(d)), "命中率%": round(d["hit"].mean() * 100, 2)} for k, d in p.groupby(by, observed=True)]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--rerun", default="")
    ap.add_argument("--dry-run", action="store_true", help="演练:只读测算期里的 2022 年,确认脚本能跑通;不记账,结果不算数")
    a = ap.parse_args()
    global OUT
    if a.dry_run:
        # 演练用的是定稿模型见过的数据,数字本身没有意义,只为确认程序从头到尾不出错。
        # 截到 12 月 20 日:最后几天的"次日结果"会用到 2023 年 1 月的行情,不碰。
        OUT = C.ROOT / "docs" / "research" / "holdout_dryrun"
        OUT.mkdir(parents=True, exist_ok=True)
        runs = []
        lo, hi = "2022-01-01", "2022-12-20"
        con = connect(allow_holdout=True, reason="回测脚本演练:只读 2022-12-20 及以前的数据(测算期内),不读回测期")
    else:
        if not a.confirm:
            print("回测期只能跑一次。确认要跑请加 --confirm;只想确认脚本能跑通请加 --dry-run。")
            return 2
        runs = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else []
        if runs and not a.rerun.strip():
            print(f"回测期已经跑过 {len(runs)} 次(最近一次 {runs[-1]['at']})。要重跑必须加 --rerun 并写明原因。")
            return 2
        OUT.mkdir(parents=True, exist_ok=True)
        meta = json.loads((MODELS / "meta_v1.json").read_text(encoding="utf-8"))
        runs.append({"at": datetime.now().isoformat(timespec="seconds"), "reason": a.rerun or "模型定稿后的第一次回测",
                     "model_sha256": meta["sha256"], "model_trained_at": meta["trained_at"]})
        LOG.write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")  # 先记账再看数据
        lo, hi = C.HOLDOUT_START, C.HOLDOUT_END
        con = connect(allow_holdout=True, reason="模型定稿后的回测期验证(第 3 步)")

    rule, ml = load_models()
    f = con.execute(f"select * from features_all where date >= date '{lo}' and date <= date '{hi}' and hit is not null order by date, code").df()
    market = add_sentiment(con.execute(f"select * from market_all where date <= date '{hi}' order by date").df())
    f["date"], market["date"] = pd.to_datetime(f["date"]), pd.to_datetime(market["date"])
    f["hit"] = f["hit"].astype(int)
    f["buyable"] = ~f["n1_open_at_limit"].astype(bool)
    f["year"] = f["date"].dt.year
    f = f.merge(market[["date", "sentiment", "tier"]], on="date", how="left")
    f["s_rule"], f["s_ml"], f["p_ml"] = rule.score(f), ml.score(f), ml.prob(f)

    cal = [d for d in market["date"] if pd.Timestamp(lo) <= d <= pd.Timestamp(hi)]
    tiers = dict(zip(market["date"], market["tier"]))
    picks = {"rule": pick(f, "s_rule"), "ml": pick(f, "s_ml")}
    codes = sorted(set().union(*[set(p["code"]) for p in picks.values()]))
    bars = con.execute(f"""
        select date, code, open, close, hfq_factor, limit_c, is_limit_up, open_at_limit, open_at_down, is_limit_down
        from bars_all where date >= date '{lo}' and date <= date '{hi}' and code in (select unnest(?))
    """, [codes]).df()
    con.close()
    bars["date"] = pd.to_datetime(bars["date"])
    hs = pd.read_csv(C.DATA / "hs300.csv", parse_dates=["date"])
    hs = hs[(hs["date"] >= cal[0]) & (hs["date"] <= cal[-1])]

    report = {
        "period": [str(cal[0])[:10], str(cal[-1])[:10]], "trading_days": len(cal), "samples": int(len(f)),
        "runs_so_far": len(runs),
        "baseline": {"全部涨停股连板率%": round(f["hit"].mean() * 100, 2),
                     "随机选5只连板率%": round(f.groupby("date")["hit"].mean().mean() * 100, 2)},
        "hs300_pct": round((hs["close"].iloc[-1] / hs["close"].iloc[0] - 1) * 100, 2),
        "versions": {},
    }
    for k, p in picks.items():
        g = p["streak"].clip(upper=3).map({1: "首板", 2: "2 板", 3: "3 板及以上"})
        daily, trades = sim.run(p[["date", "code", "rank"]], bars, cal, tiers, use_gate=True)
        td, tt = theory.run(p[["date", "code", "rank"]], bars, cal)
        daily.to_csv(OUT / f"sim_{k}_daily.csv", index=False, encoding="utf-8-sig")
        trades.to_csv(OUT / f"sim_{k}_trades.csv", index=False, encoding="utf-8-sig")
        td.to_csv(OUT / f"theory_{k}_daily.csv", index=False, encoding="utf-8-sig")
        p[["date", "code", "rank", "streak", "l1", f"s_{k}", "p_ml", "tier", "hit", "buyable", "n1_open_gap_raw"]].to_csv(
            OUT / f"picks_{k}.csv", index=False, encoding="utf-8-sig")
        report["versions"][k] = {
            "名单只数": int(len(p)), "有名单的天数占比%": round(p["date"].nunique() / len(cal) * 100, 1),
            "命中率%": round(p["hit"].mean() * 100, 2), "可买比例%": round(p["buyable"].mean() * 100, 2),
            "逐年命中率": hit_table(p, "year"), "按连板数": hit_table(p, g), "按情绪档位": hit_table(p, "tier"),
            "模拟账户": sim.summarize(daily, trades), "理论收益线(无法成交)": theory.summarize(td, tt),
        }
    report["default_version"] = max(picks, key=lambda k: report["versions"][k]["命中率%"])
    # 按 docs/holdout/PREREGISTRATION.md 第四节判定:整体命中率比基准连板率高 15 个百分点以上,且每一年都高于基准
    base_all = f["hit"].mean() * 100
    base_year = (f.groupby("year")["hit"].mean() * 100).round(2)
    report["baseline"]["逐年基准连板率%"] = {str(int(y)): float(v) for y, v in base_year.items()}
    checks = {}
    for k, p in picks.items():
        hit_year = p.groupby("year")["hit"].mean() * 100
        checks[k] = {"整体高出基准(百分点)": round(float(p["hit"].mean() * 100 - base_all), 2),
                     "整体高出 15 个百分点以上": bool(p["hit"].mean() * 100 - base_all > 15),
                     "逐年命中率%": {str(int(y)): round(float(v), 2) for y, v in hit_year.items()},
                     "每一年都高于基准": bool((hit_year > base_year.reindex(hit_year.index)).all())}
        checks[k]["通过"] = checks[k]["整体高出 15 个百分点以上"] and checks[k]["每一年都高于基准"]
    report["判定"] = checks | {"两个版本都通过": all(v["通过"] for v in checks.values()), "演练": bool(a.dry_run)}
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
