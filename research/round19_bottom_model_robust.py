"""第 2 步第十九轮:第十八轮"底部放量阳线模型"的稳健性检查。(只用测算期 2016 至 2022 年)

第十八轮里"过训练期前 10% 门槛"的交易是赚的,但换个门槛结果就变。这一轮检查它是不是碰巧。
检查项目都是事先列好的:
  一、门槛逐档:训练期前 20% 到前 2.5%,一档一档看
  二、换参数:树的深度、轮数、叶子大小、学习率各换成邻近的值,共 8 组
  三、换训练样本:训练集有放回地重抽 5 次(相当于换随机种子)
  四、加滑点:每笔来回成本再加 0.2%、0.4%
  五、去掉最赚的:把赚得最多的 1% 交易拿掉,看还剩多少
  六、统计显著性:按买入日整天重抽 1000 次,看平均收益的区间;再和"同一年随机挑同样多笔"比
  七、拆指标:只用市场情绪指标 / 只用个股指标,各训练一次,看收益来自哪边
  八、半年一段:8 个半年里几个为正

事先定的判定标准(三条都满足才算"站得住"):
  1. 门槛从前 15% 到前 5% 这四档,每笔净收益全部为正
  2. 13 组换参数、换样本的结果里,至少 10 组在前 10% 门槛下每笔净收益为正
  3. 加 0.2% 滑点后,前 10% 门槛的每笔净收益仍为正

输出: docs/research/round19_bottom_model_robust.json
用法: python -m research.round19_bottom_model_robust
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from pipeline import config as C
from research.round12_two_board_confirm import COST, portfolio
from research.round18_bottom_model import FEATS, MARKET, PARAMS, STOCK, TEST_YEARS, USE_EXITS, build_trades

QS = (80, 85, 87.5, 90, 92.5, 95, 97.5)
ALT_PARAMS = {"深度 3": {"max_depth": 3}, "深度 5": {"max_depth": 5}, "200 轮": {"max_iter": 200}, "500 轮": {"max_iter": 500},
              "叶子 100": {"min_samples_leaf": 100}, "叶子 400": {"min_samples_leaf": 400}, "学习率 0.03": {"learning_rate": 0.03},
              "学习率 0.1": {"learning_rate": 0.1}}


def walk(d: pd.DataFrame, feats: list[str], params: dict, boot_seed: int | None = None) -> pd.DataFrame:
    """逐年滚动,返回测试期的交易,带预测值和各档门槛是否通过。"""
    X, y = d[feats].astype(float), d["ret"].clip(-0.15, 0.30)
    parts = []
    for yr in TEST_YEARS:
        tr = np.flatnonzero((d["sell_date"] < pd.Timestamp(f"{yr}-01-01")).to_numpy())
        te = np.flatnonzero((d["year"] == yr).to_numpy())
        fit_idx = tr if boot_seed is None else np.random.default_rng(boot_seed * 100 + yr).choice(tr, len(tr), replace=True)
        mdl = HistGradientBoostingRegressor(**params).fit(X.iloc[fit_idx], y.iloc[fit_idx])
        t = d.iloc[te].copy()
        t["pred"] = mdl.predict(X.iloc[te])
        ptr = mdl.predict(X.iloc[tr])
        for q in QS:
            t[f"q{q}"] = t["pred"] >= np.quantile(ptr, q / 100)
        parts.append(t)
    return pd.concat(parts).reset_index(drop=True)


def net(g: pd.DataFrame, extra: float = 0.0):
    return round((g["ret"].mean() - COST - extra) * 100, 2) if len(g) else None


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_colwidth", 40)
    r, cal, _ = build_trades()
    out = {}
    for xn in USE_EXITS:
        d = r[r["exit"] == xn].reset_index(drop=True)
        print(f"\n\n================ 卖法 {xn} ================")
        base = walk(d, FEATS, PARAMS)
        res = {}

        # 一、门槛逐档
        rows = []
        for q in QS:
            g = base[base[f"q{q}"]]
            p = portfolio(g, cal) if len(g) else {}
            ys = {str(y): net(gg) for y, gg in g.groupby("year")}
            rows.append({"门槛(训练期前 x%)": 100 - q, "笔数": len(g), "净收益%": net(g), "中位数%": round((g["ret"].median() - COST) * 100, 2),
                         "胜率%": round((g["ret"] > COST).mean() * 100, 1), **ys, "为正年数": sum(v is not None and v > 0 for v in ys.values()),
                         "账户累计%": p.get("累计%"), "账户最大回撤%": p.get("最大回撤%"), "账户赚钱年数": p.get("赚钱年数")})
        t1 = pd.DataFrame(rows)
        print("一、门槛逐档:")
        print(t1.to_string(index=False))
        res["thresholds"] = rows

        # 二、三:换参数、换训练样本
        rows = []
        variants = [("原参数", PARAMS, None)] + [(k, PARAMS | v, None) for k, v in ALT_PARAMS.items()] + \
                   [(f"重抽训练样本 {s}", PARAMS, s) for s in range(1, 6)]
        for name, params, seed in variants:
            t = base if name == "原参数" else walk(d, FEATS, params, seed)
            row = {"变体": name, "排序相关": round(t["pred"].corr(t["ret"], method="spearman"), 3)}
            for q in (85, 90, 95):
                g = t[t[f"q{q}"]]
                row[f"前{100 - q}%:笔数"] = len(g)
                row[f"前{100 - q}%:净收益%"] = net(g)
            g = t[t["q90"]]
            p = portfolio(g, cal) if len(g) else {}
            row |= {"前10%:账户累计%": p.get("累计%"), "前10%:为正年数": sum((net(gg) or -1) > 0 for _, gg in g.groupby("year"))}
            rows.append(row)
        t2 = pd.DataFrame(rows)
        print("\n二、三:换参数、换训练样本(除原参数外共 13 组):")
        print(t2.to_string(index=False))
        alt = t2.iloc[1:]
        n_pos = int((alt["前10%:净收益%"] > 0).sum())
        print(f"13 组里前 10% 门槛净收益为正的 {n_pos} 组;账户累计为正的 {int((alt['前10%:账户累计%'] > 0).sum())} 组;"
              f"净收益范围 {alt['前10%:净收益%'].min()} 到 {alt['前10%:净收益%'].max()},账户累计范围 {alt['前10%:账户累计%'].min()} 到 {alt['前10%:账户累计%'].max()}")
        res["variants"] = rows

        # 四、加滑点
        g10 = base[base["q90"]]
        rows = []
        for extra in (0.0, 0.002, 0.004):
            p = portfolio(g10.assign(ret=g10["ret"] - extra), cal)
            rows.append({"每笔额外成本%": extra * 100, "净收益%": net(g10, extra), "胜率%": round((g10["ret"] > COST + extra).mean() * 100, 1),
                         "账户累计%": p["累计%"], "账户最大回撤%": p["最大回撤%"], "账户赚钱年数": p["赚钱年数"]})
        print("\n四、前 10% 门槛,加滑点:")
        print(pd.DataFrame(rows).to_string(index=False))
        res["slippage"] = rows

        # 五、去掉最赚的 1%
        cut = g10["ret"].quantile(0.99)
        trimmed = g10[g10["ret"] < cut]
        top_share = g10.nlargest(max(1, len(g10) // 100), "ret")["ret"].sum() / max(g10["ret"].sum(), 1e-9)
        print(f"\n五、前 10% 门槛共 {len(g10)} 笔,净收益 {net(g10)}%;去掉最赚的 1%({len(g10) - len(trimmed)} 笔)后 {net(trimmed)}%;"
              f"单笔最高 {g10['ret'].max() * 100:.1f}%")
        res["trim_top1pct"] = {"all": net(g10), "trimmed": net(trimmed)}

        # 六、显著性
        rng = np.random.default_rng(0)
        by_day = g10.groupby("buy_date")["ret"].agg(["sum", "count"])
        s, c = by_day["sum"].to_numpy(), by_day["count"].to_numpy()
        idx = rng.integers(0, len(s), size=(1000, len(s)))
        boots = s[idx].sum(axis=1) / c[idx].sum(axis=1) - COST
        lo, hi, p_neg = np.percentile(boots, 5) * 100, np.percentile(boots, 95) * 100, float((boots <= 0).mean())
        pool = {y: gg["ret"].to_numpy() for y, gg in base.groupby("year")}
        cnt = g10.groupby("year").size()
        rand = np.array([np.concatenate([rng.choice(pool[y], n, replace=False) for y, n in cnt.items()]).mean() for _ in range(1000)]) - COST
        p_rand = float((rand >= g10["ret"].mean() - COST).mean())
        print(f"\n六、前 10% 门槛的每笔净收益 {net(g10)}%。按买入日重抽 1000 次:九成区间 {lo:.2f}% 到 {hi:.2f}%,结果 ≤ 0 的比例 {p_neg * 100:.1f}%。")
        print(f"   同一年随机挑同样多笔 1000 次:平均 {rand.mean() * 100:.2f}%,不低于模型结果的比例 {p_rand * 100:.1f}%。")
        res["significance"] = {"ci90": [round(lo, 2), round(hi, 2)], "p_le_zero": p_neg, "random_mean": round(rand.mean() * 100, 2), "p_random_ge": p_rand}

        # 七、拆指标
        rows = []
        for name, feats in (("全部 38 个", FEATS), ("只用市场情绪 10 个", list(MARKET) + ["mkt_events"]), ("只用个股和板块", [f for f in STOCK if f != "mkt_events"])):
            t = base if feats is FEATS else walk(d, feats, PARAMS)
            g = t[t["q90"]]
            p = portfolio(g, cal) if len(g) else {}
            rows.append({"指标": name, "排序相关": round(t["pred"].corr(t["ret"], method="spearman"), 3), "前10%:笔数": len(g), "前10%:净收益%": net(g),
                         "前15%:净收益%": net(t[t["q85"]]), "前5%:净收益%": net(t[t["q95"]]), "账户累计%": p.get("累计%")})
        print("\n七、拆指标(市场那组多加了一个'全市场当天同类信号数'):")
        print(pd.DataFrame(rows).to_string(index=False))
        res["feature_groups"] = rows

        # 八、半年一段
        h = g10.assign(half=g10["buy_date"].dt.year.astype(str) + np.where(g10["buy_date"].dt.month <= 6, " 上", " 下"))
        hv = {k: net(gg) for k, gg in h.groupby("half")}
        hn = {k: len(gg) for k, gg in h.groupby("half")}
        print(f"\n八、前 10% 门槛按半年:{hv}")
        print(f"   各半年笔数:{hn};为正的半年数 {sum(v > 0 for v in hv.values())} / {len(hv)}")
        res["half_years"] = {"net": hv, "n": hn}

        # 判定
        mid = t1[t1["门槛(训练期前 x%)"].isin([15, 12.5, 10, 7.5, 5])]["净收益%"]
        c1 = bool((mid > 0).all())
        c2 = n_pos >= 10
        c3 = (net(g10, 0.002) or -1) > 0
        print(f"\n判定:① 前 15% 到前 5% 各档全部为正:{'是' if c1 else '否'};② 13 组变体至少 10 组为正:{'是' if c2 else '否'}({n_pos} 组);"
              f"③ 加 0.2% 滑点仍为正:{'是' if c3 else '否'}。结论:{'站得住' if c1 and c2 and c3 else '站不住'}")
        res["verdict"] = {"thresholds_all_positive": c1, "variants_positive": n_pos, "survives_slippage": bool(c3), "robust": bool(c1 and c2 and c3)}
        out[xn] = res

    (C.ROOT / "docs" / "research" / "round19_bottom_model_robust.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
