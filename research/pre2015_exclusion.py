"""放量大阳线信号是不是"负面信号":在 2010–2015 年(从没用过的数据)上检验。规则见 docs/pre2015/PREREGISTRATION.md。

两种用法:
  python -m research.pre2015_exclusion --reference
      演练:用主数据库 2016–2022 年(测算期,提出假设的时间段)跑同一套代码,只为确认程序没错,结果不算数。
  python -m research.pre2015_exclusion --confirm
      正式检验:用 data/pre2015/ 的 2009–2015 年数据,信号日 2010-01-01 至 2015-12-31。只跑一次,留下运行记录;
      再跑必须加 --rerun "原因"。

两种用法走的是同一段代码:先把各自的数据整理成同样的列,再用同一段 SQL 算纳入范围、涨停、信号和之后的收益。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd

from pipeline import config as C
from pipeline.db import connect

OUT = C.ROOT / "docs" / "pre2015"
LOG = OUT / "RUN_LOG.json"
HS = (5, 10, 20, 40)
H = 20                      # 主要指标的持有天数
COST = 0.0055               # 剔除再买回,一买一卖
MIN_LISTED, POST_ST, MIN_PRICE = C.MIN_LISTED_DAYS, C.POST_ST_EXCLUDE_DAYS, C.MIN_PRICE


def load_pre(con) -> tuple[str, str]:
    """2009–2015 年的 baostock 数据,整理成标准列,放进表 B。返回 (信号日起点, 终点)。"""
    pre = C.DATA / "pre2015"
    basic = pd.read_csv(C.DATA / "stock_basic.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    m = basic[(basic["type"] == "1") & basic["code"].str.match(r"^(sh\.60|sz\.00)")]
    m = m[(m["ipoDate"] <= "2015-12-31") & ((m["outDate"] == "") | (m["outDate"] >= "2009-01-01"))]
    missing = [c for c in m["code"] if not (pre / "bs" / f"{c}.parquet").exists() or not (pre / "adj" / f"{c}.parquet").exists()]
    if missing:
        raise SystemExit(f"还有 {len(missing)} 只股票没下载完(例如 {missing[:5]}),先把数据下全再正式跑")
    adj = []
    for c in m["code"]:
        a = pd.read_parquet(pre / "adj" / f"{c}.parquet")
        if len(a):
            adj.append(pd.DataFrame({"code": c, "d": pd.to_datetime(a["dividOperateDate"]), "f": pd.to_numeric(a["backAdjustFactor"])}))
    adj = pd.concat(adj, ignore_index=True)
    con.register("adj_df", adj)
    con.register("ipo_df", pd.DataFrame({"code": m["code"], "ipo_date": pd.to_datetime(m["ipoDate"])}))
    con.execute(f"""
        create table B as
        with k as (
            select code, cast(date as date) as date, open, high, low, close, preclose, volume, turn, isST = '1' as is_st
            from read_parquet('{(pre / "bs").as_posix()}/*.parquet', union_by_name = true)
            where tradestatus = '1' and close > 0
        )
        select k.code, k.date, k.open, k.high, k.low, k.close, k.preclose, k.volume, k.turn,
               k.is_st, coalesce(a.f, 1.0) as f, i.ipo_date, 1.0 as vol_mult
        from k asof left join adj_df a on k.code = a.code and k.date >= a.d
        left join ipo_df i using (code)
    """)
    return "2010-01-01", "2015-12-31"


def load_reference(con) -> tuple[str, str]:
    """主数据库 2015–2022 年(测算期)的同样几列,放进表 B。成交量单位是手,算市值时乘 100。"""
    con.execute("""
        create temp table B as
        select code, date, open, high, low, close, preclose, volume, turnover as turn, coalesce(is_st, false) as is_st,
               coalesce(hfq_factor, 1.0) as f, ipo_date, 100.0 as vol_mult
        from bars where date <= date '2022-12-31' and close > 0
    """)
    return "2016-01-01", "2022-12-31"


def build(con, start: str, end: str) -> None:
    """纳入范围、涨停、信号、之后的收益。和 PREREGISTRATION.md 第三节一一对应。"""
    leads = ", ".join(f"lead(ac, {h}) over w as c{h}" for h in HS)
    con.execute(f"""
        create temp table W0 as
        select *, close * f as ac, open * f as ao, volume / f as av,
               cast(round(close * 100) as bigint) >= (cast(round(preclose * 100) as bigint) * 11 + 5) // 10 as up,
               case when turn > 0 then close * volume * vol_mult / (turn / 100) end as fmv,
               row_number() over (partition by code order by date) as rn
        from B
    """)
    con.execute(f"""
        create temp table W as
        select *,
               lag(ac) over w as pac, lag(av) over w as pav, lag(up) over w as pup,
               avg(av) over (w rows between 5 preceding and 1 preceding) as v5,
               max(case when is_st then rn end) over (w rows between unbounded preceding and current row) as last_st,
               lead(ao) over w as o1,
               cast(round(lead(open) over w * 100) as bigint) >= (cast(round(lead(preclose) over w * 100) as bigint) * 11 + 5) // 10 as o1_limit,
               {leads}
        from W0 window w as (partition by code order by date)
    """)
    con.execute(f"""
        create temp table E as
        select *,
               ipo_date is not null and date >= ipo_date + interval {MIN_LISTED} day and not is_st
                   and (last_st is null or rn - last_st > {POST_ST}) and close >= {MIN_PRICE} as elig
        from W
    """)
    fw = ", ".join(f"c{h} / o1 - 1 as r{h}" for h in HS)
    con.execute(f"""
        create temp table X as
        select date, code, elig, up, o1_limit, fmv, close / preclose - 1 as ret1, {fw},
               elig and not coalesce(pup, false) and close / preclose - 1 >= 0.05 and ac > pac
                   and av >= 1.5 * v5 and pav > 0 and o1 is not null as sig
        from E
        where date between date '{start}' and date '{end}'
    """)


def nw_t(x, lag: int) -> float | None:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < lag + 5:
        return None
    m = x.mean()
    d = x - m
    s = d @ d / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return round(float(m / np.sqrt(s / n)), 2) if s > 0 else None


def event_study(con) -> dict:
    """信号股之后 H 天的收益,减去同一天全部纳入范围股票的平均;另算同一天同市值十分位的平均。"""
    cols = ", ".join(f"avg(r{h}) as b{h}" for h in HS)
    # 每个持有期各自求平均(avg 会跳过空值):数据末尾凑不满 20 天的日子,5 天、10 天的结果照样能算
    con.execute(f"create temp table BD as select date, {cols}, count(*) as n_elig from X where elig group by date")
    con.execute(f"""
        create temp table BS as
        with q as (select date, code, r{H}, ntile(10) over (partition by date order by fmv) as dec from X where elig and fmv is not null and r{H} is not null)
        select date, dec, avg(r{H}) as bs from q group by date, dec
    """)
    con.execute(f"""
        create temp table SIG as
        with q as (select date, code, ntile(10) over (partition by date order by fmv) as dec from X where elig and fmv is not null and r{H} is not null)
        select x.date, x.code, x.up, x.o1_limit, x.ret1, {", ".join(f"x.r{h} - d.b{h} as e{h}" for h in HS)}, x.r{H} - s.bs as es
        from X x join BD d using (date) left join q using (date, code) left join BS s on s.date = x.date and s.dec = q.dec
        where x.sig
    """)
    s = con.execute("select * from SIG order by date, code").df()
    n_days = con.execute("select count(*) from BD").fetchone()[0]
    s["date"] = pd.to_datetime(s["date"])
    s["year"] = s["date"].dt.year
    res = {"signals": int(len(s)), "signal_days": int(s["date"].nunique()), "trading_days": int(n_days),
           "signal_day_limit_up_share%": round(float(s["up"].mean() * 100), 1),
           "next_open_at_limit_share%": round(float(s["o1_limit"].fillna(False).mean() * 100), 1)}
    for h in HS:
        e = s.dropna(subset=[f"e{h}"])
        daily = e.groupby("date")[f"e{h}"].mean()
        yr = daily.groupby(daily.index.year).mean()
        res[f"H{h}"] = {"events": int(len(e)), "days": int(len(daily)), "day_mean%": round(float(daily.mean() * 100), 3),
                        "nw_t": nw_t(daily.values, h), "event_mean%": round(float(e[f"e{h}"].mean() * 100), 3),
                        "years%": {str(int(y)): round(float(v * 100), 3) for y, v in yr.items()}, "neg_years": int((yr < 0).sum()), "n_years": int(len(yr))}
    es = s.dropna(subset=["es"])
    d2 = es.groupby("date")["es"].mean()
    res["size_matched_H20"] = {"events": int(len(es)), "day_mean%": round(float(d2.mean() * 100), 3), "nw_t": nw_t(d2.values, H),
                               "years%": {str(int(y)): round(float(v * 100), 3) for y, v in d2.groupby(d2.index.year).mean().items()}}
    for name, m in (("signal_day_limit_up", s["up"]), ("signal_day_not_limit_up", ~s["up"])):
        e = s[m].dropna(subset=[f"e{H}"])
        d = e.groupby("date")[f"e{H}"].mean()
        res[f"{name}_H20"] = {"events": int(len(e)), "day_mean%": round(float(d.mean() * 100), 3), "nw_t": nw_t(d.values, H)}
    return res


def portfolio(con, start: str, end: str) -> dict:
    """等权持有全部纳入范围的股票(收盘到收盘),对比"信号出现后剔除 20 个交易日"的组合。"""
    con.execute("create temp table CAL as select date, row_number() over (order by date) as idx from (select distinct date from B)")
    con.execute(f"""
        create temp table P as
        with a as (
            select e.code, e.date, c.idx, e.elig, e.ac,
                   x.sig is not null and x.sig as sig
            from E e join CAL c using (date) left join X x on x.code = e.code and x.date = e.date
        ), b as (
            select *, lag(idx) over w as pidx, lag(elig) over w as pelig, ac / lag(ac) over w - 1 as r,
                   coalesce(sum(sig::int) over (partition by code order by idx range between {H + 1} preceding and 2 preceding), 0) > 0 as ex
            from a window w as (partition by code order by idx)
        )
        select *, ex and not coalesce(lag(ex) over (partition by code order by idx), false) as ex_start from b
    """)
    d = con.execute(f"""
        select date, avg(r) as r_all, avg(r) filter (where not ex) as r_ex, count(*) as n, count(*) filter (where ex) as n_ex,
               count(*) filter (where ex_start) as n_start
        from P where pidx = idx - 1 and pelig and r is not null and date between date '{start}' and date '{end}'
        group by date order by date
    """).df()
    d["date"] = pd.to_datetime(d["date"])
    d["cost"] = d["n_start"] * COST / (d["n"] - d["n_ex"]).clip(lower=1)
    d["e_gross"] = d["r_ex"] - d["r_all"]
    d["e_net"] = d["e_gross"] - d["cost"]
    years = {}
    for y, g in d.groupby(d["date"].dt.year):
        base = (1 + g["r_all"]).prod()
        years[str(int(y))] = {"gross%": round(float(((1 + g["r_ex"]).prod() / base - 1) * 100), 2),
                              "net%": round(float(((1 + g["r_ex"] - g["cost"]).prod() / base - 1) * 100), 2),
                              "index%": round(float((base - 1) * 100), 2), "cost%": round(float(g["cost"].sum() * 100), 2)}
    n_years = (d["date"].iloc[-1] - d["date"].iloc[0]).days / 365.25
    tot_g = (1 + d["r_ex"]).prod() / (1 + d["r_all"]).prod()
    tot_n = (1 + d["r_ex"] - d["cost"]).prod() / (1 + d["r_all"]).prod()
    return {"days": int(len(d)), "avg_stocks": round(float(d["n"].mean()), 0), "avg_excluded": round(float(d["n_ex"].mean()), 1),
            "avg_excluded_share%": round(float((d["n_ex"] / d["n"]).mean() * 100), 2),
            "ann_excess_gross%": round(float((tot_g ** (1 / n_years) - 1) * 100), 2), "ann_excess_net%": round(float((tot_n ** (1 / n_years) - 1) * 100), 2),
            "ann_cost%": round(float(d["cost"].sum() / n_years * 100), 2), "nw_t_daily_net": nw_t(d["e_net"].values, H),
            "index_total%": round(float(((1 + d["r_all"]).prod() - 1) * 100), 1), "years": years,
            "pos_years_net": sum(1 for v in years.values() if v["net%"] > 0), "n_years": len(years)}


def verdict(es: dict, pf: dict) -> dict:
    p = es[f"H{H}"]
    need = max(1, p["n_years"] - 2) if p["n_years"] >= 4 else p["n_years"]   # 6 年里至少 4 年
    primary = {"1 每日超额的平均值小于 0": p["day_mean%"] < 0, "2 Newey-West t 值不高于 -2": (p["nw_t"] if p["nw_t"] is not None else 0) <= -2,
               f"3 {p['n_years']} 年里至少 {need} 年为负": p["neg_years"] >= need}
    sm = es["size_matched_H20"]
    pos_need = max(1, pf["n_years"] - 2) if pf["n_years"] >= 4 else pf["n_years"]
    return {"primary": {k: bool(v) for k, v in primary.items()}, "primary_passed": all(primary.values()),
            "A_size_matched": bool(sm["day_mean%"] < 0 and (sm["nw_t"] if sm["nw_t"] is not None else 0) <= -2),
            "B_exclusion_portfolio": bool(pf["ann_excess_net%"] > 0 and pf["pos_years_net"] >= pos_need)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--rerun", default="")
    a = ap.parse_args()
    if a.reference == a.confirm:
        print("必须二选一:--reference(2016–2022 年演练,不算数)或 --confirm(2010–2015 年正式检验,只跑一次)")
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    if a.confirm:
        log = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else []
        if log and not a.rerun.strip():
            print(f"已经正式跑过 {len(log)} 次。要再跑必须写明原因:--rerun \"原因\",次数会如实记录")
            return 2
        con = duckdb.connect()
        con.execute(f"set temp_directory = '{(C.DATA / 'duck_tmp').as_posix()}'; set memory_limit = '1400MB'; set threads = 2")
        start, end = load_pre(con)
        tag = "正式检验 2010–2015"
    else:
        con = connect()
        con.execute(f"set temp_directory = '{(C.DATA / 'duck_tmp').as_posix()}'; set memory_limit = '1400MB'; set threads = 2")
        start, end = load_reference(con)
        tag = "演练 2016–2022(提出假设的时间段,不算数)"
    print(f"【{tag}】信号日 {start} 至 {end}", flush=True)
    build(con, start, end)
    es = event_study(con)
    pf = portfolio(con, start, end)
    con.close()
    v = verdict(es, pf)

    print(f"\n纳入范围的交易日 {es['trading_days']},信号 {es['signals']} 个,分布在 {es['signal_days']} 天;"
          f"信号日本身涨停的占 {es['signal_day_limit_up_share%']}%,次日开盘就涨停的占 {es['next_open_at_limit_share%']}%")
    rows = [{"持有天数": h, "事件数": es[f"H{h}"]["events"], "每日超额平均%": es[f"H{h}"]["day_mean%"], "NW t": es[f"H{h}"]["nw_t"],
             "按事件平均%": es[f"H{h}"]["event_mean%"], "为负的年数": f"{es[f'H{h}']['neg_years']}/{es[f'H{h}']['n_years']}",
             **es[f"H{h}"]["years%"]} for h in HS]
    pd.set_option("display.width", 250)
    print("\n一、信号股相对同一天全部股票的超额(从次日开盘到第 H 天收盘):")
    print(pd.DataFrame(rows).to_string(index=False))
    sm = es["size_matched_H20"]
    print(f"\nA. 控制市值(同一天同市值十分位,H=20):每日超额平均 {sm['day_mean%']}%,NW t {sm['nw_t']},逐年 {sm['years%']}")
    for k in ("signal_day_limit_up_H20", "signal_day_not_limit_up_H20"):
        print(f"   {k}: {es[k]}")
    print(f"\nB. 剔除组合(等权持有全部纳入范围的股票,信号后剔除 20 天):平均每天剔除 {pf['avg_excluded']} 只(占 {pf['avg_excluded_share%']}%),"
          f"基准组合累计 {pf['index_total%']}%")
    print(f"   年化超额:扣成本前 {pf['ann_excess_gross%']}%,成本 {pf['ann_cost%']}%,扣成本后 {pf['ann_excess_net%']}%,每日超额的 NW t {pf['nw_t_daily_net']};"
          f"扣成本后为正的年数 {pf['pos_years_net']}/{pf['n_years']}")
    print(pd.DataFrame(pf["years"]).T.to_string())
    print(f"\n判定({tag}):")
    for k, ok in v["primary"].items():
        print(f"  {'通过' if ok else '未通过'}  {k}")
    print(f"  主要判定:{'通过' if v['primary_passed'] else '没有通过'};A 控制市值:{'通过' if v['A_size_matched'] else '没有通过'};"
          f"B 剔除组合:{'通过' if v['B_exclusion_portfolio'] else '没有通过'}")

    payload = {"mode": "confirm" if a.confirm else "reference", "run_at": datetime.now().isoformat(timespec="seconds"),
               "signal_days": [start, end], "event_study": es, "portfolio": pf, "verdict": v}
    if a.confirm:
        out = OUT / ("result.json" if not log else f"result_run{len(log) + 1}.json")
        log.append({"run_at": payload["run_at"], "n": len(log) + 1, "reason": a.rerun.strip() or "首次", "primary_passed": v["primary_passed"]})
        LOG.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        out = OUT / "reference_2016_2022.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("已写入", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
