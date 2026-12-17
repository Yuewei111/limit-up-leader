"""把模拟仓的结果(docs/live/,由 research/paper_live.py 生成)整理给网站。

输出: site/public/data/live.json
用法: 先 python -m research.paper_live,再 python -m research.live_export
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime

import pandas as pd

from pipeline import config as C
from pipeline.db import connect

SRC = C.ROOT / "docs" / "live" / "summary.json"
OUT = C.ROOT / "site" / "public" / "data" / "live.json"


def num(x, d=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), d)


def stats(daily: pd.DataFrame, cash0: float) -> dict:
    e = daily["equity"].astype(float)
    return {"final": num(e.iloc[-1], 0), "ret": num((e.iloc[-1] / cash0 - 1) * 100), "dd": num((e / e.cummax() - 1).min() * 100)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    s = json.loads(SRC.read_text(encoding="utf-8"))
    cash0 = s["cash0"]
    sd = pd.DataFrame(s["streak"]["daily"])
    bd = pd.DataFrame(s["bottom"]["daily"])
    dates = list(sd["date"])                                      # 连板账户从 11-10(只出名单那天)开始,作为日期轴
    first, last = dates[0], dates[-1]
    beq = dict(zip(bd["date"], bd["equity"]))

    bench, bench_ret = {}, {}
    for key, f in (("csi1000", "sh000852"), ("hs300", "sh000300")):
        d = pd.read_parquet(C.DATA / "index_pub" / f"{f}.parquet")
        x = d.assign(date=pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")).set_index("date")["close"].astype(float)
        base = x[x.index <= first].iloc[-1]
        bench[key] = [num(x[x.index <= t].iloc[-1] / base, 4) for t in dates]
        bench_ret[key] = num((bench[key][-1] - 1) * 100)

    con = connect(True, "模拟仓结果整理给网站(只读最后一天的收盘价给持仓估值)")
    names = dict(con.execute("select code, name from stocks").fetchall())

    # 连板账户:sim.py 的交易记录里,持有中的那几笔没有市值,这里按最后一天收盘价补上
    st = pd.DataFrame(s["streak"]["trades"])
    held = st[st["status"] == "持有中"]
    px = {}
    if len(held):
        q = con.execute("""select code, date, close, coalesce(hfq_factor, 1) as f from bars
                           where code in (select unnest(?)) and date <= ? order by code, date""", [list(held["code"]), last]).df()
        q["date"] = pd.to_datetime(q["date"]).dt.strftime("%Y-%m-%d")
        px = {c: g.set_index("date") for c, g in q.groupby("code")}
    con.close()
    streak_trades, fails = [], {}
    for t in st.to_dict("records"):
        if t["status"] == "买入失败":
            fails[t["note"]] = fails.get(t["note"], 0) + 1
            continue
        row = {"code": t["code"], "name": t.get("名称") or names.get(t["code"], ""), "signal": t["signal_date"], "buy": t["buy_date"],
               "buy_px": num(t.get("buy_price"), 3), "cost": num(t.get("cost")), "status": "sold" if t["status"] == "已卖出" else "held"}
        if row["status"] == "sold":
            row |= {"sell": t["sell_date"], "sell_px": num(t.get("sell_price"), 3), "pnl": num(t.get("pnl")), "ret": num(t["ret"] * 100),
                    "note": t.get("note") or ""}
        else:
            g = px[t["code"]]
            shares = round(t["cost"] / (t["buy_price"] * (1 + C.COMMISSION)))
            f0 = g.loc[t["buy_date"], "f"]
            val = shares * g["f"].iloc[-1] / f0 * g["close"].iloc[-1]
            row |= {"sell": None, "sell_px": None, "pnl": num(val - t["cost"]), "ret": num((val / t["cost"] - 1) * 100),
                    "note": f"按 {g.index[-1]} 收盘价估值"}
        streak_trades.append(row)

    bottom_trades, skips = [], {}
    for t in s["bottom"]["trades"]:
        if t["状态"] == "跳过":
            skips[t["备注"]] = skips.get(t["备注"], 0) + 1
            continue
        bottom_trades.append({"code": t["代码"], "name": t["名称"], "signal": t["信号日"], "buy": t["买入日"], "buy_px": num(t["买入价"], 3),
                              "shares": int(t["股数"]), "cost": num(t["买入金额"]), "sell": t.get("卖出日"), "sell_px": num(t.get("卖出价"), 3),
                              "pnl": num(t["盈亏"]), "ret": num(t["收益率%"]), "status": "sold" if t["状态"] == "已卖出" else "held",
                              "note": t.get("备注") or ""})
    bottom_trades.sort(key=lambda r: (r["buy"], -(r["ret"] or 0)))

    out = {
        "updated_at": datetime.now().isoformat(timespec="seconds"), "run_at": s["run_at"], "period": s["period"], "cash0": cash0,
        "dates": dates, "bench": bench, "bench_ret": bench_ret,
        "streak": {**stats(sd, cash0), "curve": [num(v / cash0, 4) for v in sd["equity"]], "n_pos": [int(v) for v in sd["n_pos"]],
                   "picks": s["streak"]["picks"], "hit_rate": s["streak"]["hit_rate"], "base_hit_rate": s["streak"]["base_hit_rate"],
                   "trades": streak_trades, "fails": fails},
        "bottom": {**stats(bd, cash0), "curve": [num(beq.get(t, cash0) / cash0, 4) for t in dates],
                   "exposure": [num(r["exposure%"], 1) for r in [dict(date=first, **{"exposure%": 0})] + s["bottom"]["daily"]],
                   "signals": s["bottom"]["signals"], "selected": s["bottom"]["selected"], "threshold": num(s["bottom"]["threshold"], 5),
                   "trades": bottom_trades, "skips": skips},
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"已写入 {OUT}:{first} 至 {last};连板 {out['streak']['ret']}%,底部放量 {out['bottom']['ret']}%,指数 {bench_ret}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
