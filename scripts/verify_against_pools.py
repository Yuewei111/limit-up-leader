"""把从日线还原的涨停名单、连板数、炸板名单,和存档的东方财富股池逐日核对(只比主板)。

这一步会读到回测期的日期(存档都在 2026 年),但只核对数据本身对不对,不看任何指标或模型的效果。
结果写到 docs/probe/verify_pools.json。
用法: python scripts/verify_against_pools.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.config import ARCHIVE_RAW, ROOT  # noqa: E402
from pipeline.db import connect  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
con = connect(allow_holdout=True, reason="核对还原的涨停名单和存档股池是否一致,不涉及模型效果")

MAIN = r"^(60|00)"
summary, details = [], {}
for day_dir in sorted(p for p in ARCHIVE_RAW.iterdir() if p.is_dir() and p.name.isdigit()):
    day = day_dir.name
    iso = f"{day[:4]}-{day[4:6]}-{day[6:]}"
    zt = pd.read_csv(day_dir / "zt.csv", dtype={"代码": str})
    zt = zt[zt["代码"].str.match(MAIN)]
    zb_path = day_dir / "zb.csv"
    zb = pd.read_csv(zb_path, dtype={"代码": str}) if zb_path.stat().st_size > 10 else pd.DataFrame(columns=["代码", "名称"])
    zb = zb[zb["代码"].astype(str).str.match(MAIN)]

    mine = con.execute("""
        select code, s.name, close, preclose, limit_c / 100.0 as limit_price, is_limit_up, is_over_limit,
               is_one_word, is_broken, streak, eligible, pct_chg
        from bars b left join stocks s using (code)
        where date = ? and (is_limit_up or is_broken or is_over_limit)
    """, [iso]).df()
    up = mine[mine["is_limit_up"]]
    pool, rule = set(zt["代码"]), set(up["code"])
    only_pool, only_rule = sorted(pool - rule), sorted(rule - pool)

    both = zt.merge(up, left_on="代码", right_on="code")
    streak_diff = both[both["连板数"] != both["streak"]]

    brk = set(mine[mine["is_broken"]]["code"])
    zbs = set(zb["代码"])

    summary.append({
        "日期": day, "池(主板)": len(pool), "还原": len(rule), "只在池里": len(only_pool), "只在还原里": len(only_rule),
        "连板数不同": len(streak_diff), "炸板池": len(zbs), "还原炸板": len(brk),
        "炸板只在池里": len(zbs - brk), "炸板只在还原里": len(brk - zbs),
    })
    name_of = dict(zip(zt["代码"], zt["名称"])) | dict(zip(mine["code"], mine["name"]))
    details[day] = {
        "only_pool": [{"code": c, "name": name_of.get(c)} for c in only_pool],
        "only_rule": up[up["code"].isin(only_rule)][["code", "name", "close", "preclose", "limit_price", "pct_chg", "eligible", "streak"]].to_dict("records"),
        "streak_diff": streak_diff[["代码", "名称", "连板数", "streak", "涨停统计"]].to_dict("records"),
        "zb_only_pool": [{"code": c, "name": name_of.get(c) or dict(zip(zb["代码"], zb["名称"])).get(c)} for c in sorted(zbs - brk)],
        "zb_only_rule": mine[mine["code"].isin(brk - zbs)][["code", "name", "close", "limit_price", "pct_chg"]].to_dict("records"),
    }

s = pd.DataFrame(summary)
print(s.to_string(index=False))
print("\n合计:", s.drop(columns="日期").sum().to_dict())
for day, d in details.items():
    for k in ("only_pool", "only_rule", "streak_diff"):
        if d[k]:
            print(f"\n{day} {k}:")
            for row in d[k][:12]:
                print("   ", row)
zb_rule = [(day, r["code"], r["name"]) for day, d in details.items() for r in d["zb_only_rule"]]
zb_pool = [(day, r["code"], r["name"]) for day, d in details.items() for r in d["zb_only_pool"]]
print("\n炸板只在还原里(前 15):", zb_rule[:15])
print("炸板只在池里(前 15):", zb_pool[:15])

out = ROOT / "docs" / "probe" / "verify_pools.json"
out.write_text(json.dumps({"summary": summary, "details": details}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print("\n已写入", out)
