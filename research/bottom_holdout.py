"""底部放量阳线模型 v1 的正式回测脚本。判定规则见 docs/holdout/PREREGISTRATION.md,规格见 models/bottom_spec_v1.json。

两种用法:
  python -m research.bottom_holdout --dry-run
      演练:只读测算期。用 2022 年之前已卖出的交易训练,检验 2022 年。用来确认脚本本身没有问题。
  python -m research.bottom_holdout --confirm
      正式回测:用 2023 年之前已卖出的交易训练(只训练这一次),检验 2023-01-01 至 2026-10-31。
      回测期只能干净地跑一次。跑过之后再跑必须加 --rerun "原因",次数会记进 docs/holdout/BOTTOM_RUN_LOG.json。

和研究阶段不同的地方只有三处:模型不逐年滚动,只训练一次;成本按卖出日的印花税算;判定用的基准是中证 1000。
信号、买点、卖法、指标、参数、门槛、仓位都和规格一致,用的是同一套函数。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from pipeline import config as C
from pipeline.bottom_account import run_account, summarize
from pipeline.db import connect
from research import round20_exit_study as r20
from research.round18_bottom_model import PARAMS, build_trades
from research.round23_account_selection import CANDS

r20.K = 61
SEEDS = (0, 1, 2, 3, 4)
STAKE = 0.02
RANK_FEATS = [f"{f}__rk" for f in r20.STOCK_FEATS]
LOG = C.ROOT / "docs" / "holdout" / "BOTTOM_RUN_LOG.json"
REASON = "模型已定稿,按 docs/holdout/PREREGISTRATION.md 做唯一一次正式回测"


def cost_of(sell_date: pd.Series) -> np.ndarray:
    duty = np.where(sell_date >= pd.Timestamp(C.STAMP_DUTY_CUT_DATE), C.STAMP_DUTY_NEW, C.STAMP_DUTY_OLD)
    return 2 * C.SLIPPAGE + 2 * C.COMMISSION + duty


def tstat(x: pd.Series) -> float | None:
    return round(float(x.mean() / x.std() * np.sqrt(len(x))), 2) if len(x) > 2 and x.std() > 0 else None


def load_index(name: str, cal: list, last) -> pd.Series:
    d = pd.read_parquet(C.DATA / "index_pub" / f"{name}.parquet")
    dc = "date" if "date" in d.columns else d.columns[0]
    cc = "close" if "close" in d.columns else [c for c in d.columns if "close" in str(c).lower() or "收盘" in str(c)][0]
    d[dc] = pd.to_datetime(d[dc])
    return d[d[dc] <= last].set_index(dc)[cc].astype(float).reindex(cal).ffill()   # 检验区间之后的行不读


def evaluate(g: pd.DataFrame, w: pd.DataFrame, bench: dict[str, pd.Series], prev_day: dict, cal: list, con) -> dict:
    """g:过门槛、已按买入顺序排好的交易;w:检验期内全部触发的交易。"""
    out = {"笔数": int(len(g)), "买入日数": int(g["buy_date"].nunique()), "个股毛收益%": round(float(g["ret"].mean()) * 100, 2),
           "扣成本净收益%": round(float((g["ret"] - g["cost"]).mean()) * 100, 2), "胜率%": round(float((g["ret"] > g["cost"]).mean()) * 100, 1)}
    b0 = g["buy_date"].map(prev_day)
    marks_cols = {}
    for name, s in bench.items():
        mk = s.reindex(g["sell_date"]).to_numpy() / s.reindex(b0).to_numpy() - 1
        ex = g["ret"].to_numpy() - mk - g["cost"].to_numpy()
        byd = pd.Series(ex, index=g["buy_date"].to_numpy()).groupby(level=0).mean()
        yr = pd.Series(ex, index=g["year"].to_numpy()).groupby(level=0).mean()
        out[name] = {"同期指数%": round(float(np.nanmean(mk)) * 100, 2), "超额(扣成本)%": round(float(np.nanmean(ex)) * 100, 2), "按买入日的 t 值": tstat(byd),
                     "逐年超额%": {str(int(y)): round(float(v) * 100, 2) for y, v in yr.items()}, "超额为正的年数": int((yr > 0).sum())}
        marks_cols[name] = (mk, s.reindex(b0).to_numpy())
    day_all = w.groupby("buy_date")["ret"].mean()
    pick = g.groupby("buy_date")["ret"].agg(["mean", "size"])
    diff = pick["mean"] - day_all.reindex(pick.index)
    out["同日选股多出%"] = round(float((diff * pick["size"]).sum() / pick["size"].sum()) * 100, 2)
    out["同日选股 t 值"] = tstat(diff)

    px = con.execute("""select date, code, close * coalesce(hfq_factor, 1) as ac from bars
                        where date >= ? and code in (select unnest(?))""", [cal[0] - pd.Timedelta(days=20), sorted(g["code"].unique())]).df()
    px["date"] = pd.to_datetime(px["date"])
    marks = px.pivot(index="date", columns="code", values="ac").reindex(cal).ffill()
    for name, s in bench.items():
        marks[name] = s.reindex(cal).to_numpy()
    ci = {d: i for i, d in enumerate(cal)}
    buy_close = marks.to_numpy()[[ci[b] for b in g["buy_date"]], marks.columns.get_indexer(g["code"])]
    a = run_account(g.assign(mark_id=g["code"], mark_base=buy_close / g["c0"].to_numpy()), cal, marks, STAKE, g["cost"].to_numpy())
    out["账户"] = summarize(a["curve"]) | {"成交笔数": int(a["taken"].sum()), "平均仓位%": round(float(a["expo"].mean()) * 100, 0)}
    for name, (mk, base) in marks_cols.items():
        b = run_account(g.assign(ret=mk, mark_id=name, mark_base=base), cal, marks, STAKE, 0.0)
        out[name]["基准账户"] = summarize(b["curve"])
        out[name]["账户减基准%"] = round(out["账户"]["cum"] - out[name]["基准账户"]["cum"], 1)
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--rerun", default="")
    ap.add_argument("--extend-to", default="", help="补充运行:把检验延到这一天(如 2026-11-10)。B20、B10 各自只要求买入后有够它卖出的行情;"
                                                  "M5、M10 到数据最后一天还没卖出的,按最后一天收盘价估值。必须同时给 --confirm 和 --rerun 原因。"
                                                  "结果另存,不替换第一次的正式结论")
    ap.add_argument("--only", default="B20,B10", help="补充运行时算哪几个候选,逗号分隔")
    args = ap.parse_args()
    if args.extend_to and not (args.confirm and args.rerun.strip()):
        print("--extend-to 是回测期的再次运行,必须同时给 --confirm 和 --rerun \"原因\"")
        return 2
    if args.dry_run == args.confirm:
        print("必须二选一:--dry-run(只读测算期的演练)或 --confirm(正式回测,只能干净地跑一次)")
        return 2
    real = args.confirm
    if real:
        log = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else []
        if log and not args.rerun.strip():
            print(f"回测期已经跑过 {len(log)} 次。要再跑必须写明原因:--rerun \"原因\"。次数会如实记录。")
            return 2
        train_end, test_start, test_end = pd.Timestamp(C.HOLDOUT_START), pd.Timestamp(C.HOLDOUT_START), pd.Timestamp(C.HOLDOUT_END)
    else:
        train_end, test_start, test_end = pd.Timestamp("2022-01-01"), pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31")
    extend = bool(args.extend_to)
    first_end = test_end                                  # 第一次正式运行的检验终点,补充运行时用来切出"原区间"
    if extend:
        test_end = pd.Timestamp(args.extend_to)
    stop = test_end + pd.Timedelta(days=1)
    reason = (REASON if not extend else f"回测期补充运行:{args.rerun.strip()}") if real else ""
    tag = "【补充运行】" if extend else ("【正式回测】" if real else "【演练,只读测算期】")
    print(f"{tag}训练:{train_end.date()} 之前已卖出的交易;检验:{test_start.date()} 至 {test_end.date()}")

    r, _, n_ev = build_trades(real, reason, stop)
    T0 = r[r["exit"].str.startswith("C")].reset_index(drop=True)

    def prep(k: int, pad: bool):
        """按"买入后要有 k-1 个交易日的行情"取出交易的价格路径;pad=True 时到数据最后一天还没卖出的也保留。"""
        r20.K = k
        T = T0.copy()
        P = r20.load_paths(T, real, reason, stop, pad_end=pad)
        keep = P["ok"]
        T = T[keep].reset_index(drop=True)
        P = {kk: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for kk, v in P.items()}
        S = r20.Sim(P)
        T["c0"] = P["c"][:, 0]
        for f in r20.STOCK_FEATS:
            T[f"{f}__rk"] = T.groupby("buy_date")[f].rank(pct=True)
        return T, P, S

    # 正式运行:四个候选都用 61(买入日 + 60 天)。
    # 补充运行:B20、B10 留 5 天给"收盘跌停顺延";M5、M10 最长拿 60 天,到数据最后一天还没卖出的按那天收盘价估值。
    only = [x.strip() for x in args.only.split(",") if x.strip()]
    K_OF = {"B20": (26, False), "B10": (16, False), "M5": (61, True), "M10": (61, True)}
    plan = [(c, key, 61, False) for c, key in CANDS.items()] if not extend else \
           [(c, key, *K_OF[c.split()[0]]) for c, key in CANDS.items() if c.split()[0] in only]
    prepared = {}

    con = connect(real, reason)
    m = con.execute("select date, mkt_ret from market where date >= date '2018-12-01' and date <= ? order by date", [test_end]).df()
    m["date"] = pd.to_datetime(m["date"])
    all_days = list(m["date"])
    prev_day = dict(zip(all_days[1:], all_days[:-1]))
    cal = [d for d in all_days if d >= test_start]
    bench = {"中证 1000": load_index("sh000852", all_days, test_end),
             "主板等权": pd.Series((1 + m["mkt_ret"].fillna(0)).cumprod().to_numpy(), index=m["date"])}

    results, last_buy, last_buys = {}, None, {}
    for cname, key, k, pad in plan:
        cid = cname.split()[0]
        if (k, pad) not in prepared:
            prepared = {(k, pad): prep(k, pad)}           # 只留当前这一份,省内存
        T, P, S = prepared[(k, pad)]
        ret, day = S.run(*key)
        d = T.assign(ret=ret, sell_date=P["dates"][S.rows, day].astype("datetime64[ns]"),
                     open_at_end=day >= P["nreal"])     # 卖出日落在补出来的日子里 = 到数据最后一天还没平仓
        d["cost"] = cost_of(d["sell_date"])
        tr = (d["sell_date"] < train_end).to_numpy()
        te = ((d["buy_date"] >= test_start) & (d["sell_date"] <= test_end)).to_numpy()
        X, y = d[r20.STOCK_FEATS].astype(float), d["ret"].clip(-0.15, 0.30)
        Xr = d[r20.STOCK_FEATS + RANK_FEATS].astype(float)
        n_day = d.groupby("buy_date")["ret"].transform("size")
        y_rel = y - d.groupby("buy_date")["ret"].transform(lambda s: s.clip(-0.15, 0.30).mean())
        w_all = d[te].copy()
        last_buy = w_all["buy_date"].max()
        last_buys[cid] = str(pd.Timestamp(last_buy).date())
        per_seed = {}
        for seed in SEEDS:
            ps = PARAMS | {"random_state": seed}
            mdl = HistGradientBoostingRegressor(**ps).fit(X[tr], y[tr])
            rk = HistGradientBoostingRegressor(**ps).fit(Xr[tr & (n_day >= 5).to_numpy()], y_rel[tr & (n_day >= 5).to_numpy()])
            thr = float(np.quantile(mdl.predict(X[tr]), 0.90))
            w = w_all.assign(pred=mdl.predict(X[te]), rk=rk.predict(Xr[te]))
            g = w[w["pred"] >= thr].sort_values(["buy_date", "rk"], ascending=[True, False]).reset_index(drop=True)
            per_seed[seed] = evaluate(g, w, bench, prev_day, cal, con) | {"门槛": round(thr, 5), "检验期全部触发的交易": int(len(w)),
                                                                        "全部触发的净收益%": round(float((w["ret"] - w["cost"]).mean()) * 100, 2)}
            if extend and seed == 0:
                # 拆成两段分别看:第一次运行覆盖的买入日(到 2026-07-30),和这次新补进来的
                cut = pd.Timestamp("2026-07-30")
                cal_old = [x for x in cal if x <= first_end]
                old_g = (g["buy_date"] <= cut) & (g["sell_date"] <= first_end)
                old_w = (w["buy_date"] <= cut) & (w["sell_date"] <= first_end)
                per_seed[seed]["原区间(买入日到 2026-07-30,账户到 2026-10-30)"] = evaluate(
                    g[old_g].reset_index(drop=True), w[old_w], bench, prev_day, cal_old, con)
                gn, wn = g[g["buy_date"] > cut], w[w["buy_date"] > cut]
                go = g[g["open_at_end"]]
                seg = {"笔数": int(len(gn)), "买入日数": int(gn["buy_date"].nunique()),
                       "其中到数据最后一天还没卖出(按那天收盘估值)": int(go.shape[0]),
                       "未平仓的每笔(扣成本,估值)%": round(float((go["ret"] - go["cost"]).mean()) * 100, 2) if len(go) else None,
                       "个股毛收益%": round(float(gn["ret"].mean()) * 100, 2) if len(gn) else None,
                       "扣成本净收益%": round(float((gn["ret"] - gn["cost"]).mean()) * 100, 2) if len(gn) else None,
                       "全部触发的交易": int(len(wn)), "全部触发的净收益%": round(float((wn["ret"] - wn["cost"]).mean()) * 100, 2) if len(wn) else None}
                b0 = gn["buy_date"].map(prev_day)
                for bn, s in bench.items():
                    mk = s.reindex(gn["sell_date"]).to_numpy() / s.reindex(b0).to_numpy() - 1
                    seg[f"{bn}:同期指数%"] = round(float(np.nanmean(mk)) * 100, 2) if len(gn) else None
                    seg[f"{bn}:超额(扣成本)%"] = round(float(np.nanmean(gn["ret"].to_numpy() - mk - gn["cost"].to_numpy())) * 100, 2) if len(gn) else None
                per_seed[seed]["新补的(买入日 2026-07-31 之后)"] = seg
            print(f"  完成 {cid} 种子 {seed}", flush=True)
        results[cid] = per_seed
    con.close()

    # ---------- 输出 ----------
    print(f"\n信号 {n_ev} 次;检验区间内最后一个买入日 {last_buys}")
    rows = []
    for cid, ps in results.items():
        s0 = ps[0]
        for bn in bench:
            b = s0[bn]
            beats = sum(1 for s in SEEDS if ps[s]["账户"]["cum"] > ps[s][bn]["基准账户"]["cum"])
            rows.append({"候选": cid, "基准": bn, "笔数": s0["笔数"], "毛收益%": s0["个股毛收益%"], "同期指数%": b["同期指数%"], "超额(扣成本)%": b["超额(扣成本)%"],
                         "t 值": b["按买入日的 t 值"], "超额为正年数": b["超额为正的年数"], "逐年超额": b["逐年超额%"], "账户累计%": s0["账户"]["cum"],
                         "回撤%": s0["账户"]["dd"], "夏普": s0["账户"]["sharpe"], "基准账户%": b["基准账户"]["cum"], "账户好于基准的种子": f"{beats}/5",
                         "5 种子超额范围": f"{min(ps[s][bn]['超额(扣成本)%'] for s in SEEDS)} 到 {max(ps[s][bn]['超额(扣成本)%'] for s in SEEDS)}"})
    pd.set_option("display.width", 330)
    pd.set_option("display.max_colwidth", 60)
    print(pd.DataFrame(rows).to_string(index=False))

    checks, passed = {}, None
    kind = "补充运行,不替换第一次的正式结论" if extend else ("正式" if real else "演练,不算数")
    if "B20" in results:                                   # 判定只看 B20;只补算别的候选时不判定
        b20, bn = results["B20"], "中证 1000"
        x = b20[0][bn]
        n_years = len(x["逐年超额%"])
        need_years = n_years - 1 if n_years >= 2 else 1      # 四个年份里至少三个;演练只有一年时就要求这一年
        beats = sum(1 for s in SEEDS if b20[s]["账户"]["cum"] > b20[s][bn]["基准账户"]["cum"])
        checks = {"1 每笔超额(扣成本)大于 0": x["超额(扣成本)%"] > 0, "2 按买入日的 t 值不低于 2": (x["按买入日的 t 值"] or 0) >= 2,
                  f"3 超额为正的年份不少于 {need_years} 个(共 {n_years} 个)": x["超额为正的年数"] >= need_years,
                  "4 账户好于基准账户,且 5 个种子里至少 4 个成立": b20[0]["账户"]["cum"] > x["基准账户"]["cum"] and beats >= 4}
        passed = all(checks.values())
        print(f"\nB20 对中证 1000 的判定({kind}):")
        for k, v in checks.items():
            print(f"  {'通过' if v else '未通过'}  {k}")
        print(f"  结论:{'通过' if passed else '没有通过'}")
    else:
        print(f"\n这次没有算 B20,不做判定({kind})。")
    print("各候选最后一个买入日:", last_buys)
    if extend:
        for cid, ps in results.items():
            old = ps[0]["原区间(买入日到 2026-07-30,账户到 2026-10-30)"]
            new = ps[0]["新补的(买入日 2026-07-31 之后)"]
            print(f"\n{cid} 拆开看(规格种子):")
            print(f"  原区间:笔数 {old['笔数']},对中证 1000 的超额(扣成本){old['中证 1000']['超额(扣成本)%']}%,账户 {old['账户']['cum']}%,"
                  f"基准账户 {old['中证 1000']['基准账户']['cum']}%(应和第一次正式运行一致)")
            print(f"  新补的:{new}")
            print(f"  合起来:账户 {ps[0]['账户']['cum']}%,回撤 {ps[0]['账户']['dd']}%,夏普 {ps[0]['账户']['sharpe']},逐年 {ps[0]['账户']['years']};"
                  f"基准账户(中证 1000){ps[0]['中证 1000']['基准账户']['cum']}%,逐年 {ps[0]['中证 1000']['基准账户']['years']}")

    payload = {"mode": ("holdout_extended" if extend else "holdout") if real else "dry_run", "run_at": datetime.now().isoformat(timespec="seconds"),
               "train_before": str(train_end.date()), "test": [str(test_start.date()), str(test_end.date())],
               "last_buy_date": last_buys, "events": int(n_ev),
               "b20_checks": {k: bool(v) for k, v in checks.items()}, "b20_passed": passed, "results": results}
    if real:
        out = C.ROOT / "docs" / "holdout" / (f"bottom_result_run{len(log) + 1}_extended.json" if extend else "bottom_result.json")
        log.append({"run_at": payload["run_at"], "n": len(log) + 1, "reason": args.rerun.strip() or "首次", "b20_passed": passed,
                    **({"extend_to": str(test_end.date()), "candidates": list(results), "note": "补充运行,第一次的结论仍是正式结论"} if extend else {})})
        LOG.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        out = C.ROOT / "docs" / "research" / "bottom_holdout_dryrun.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("已写入", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
