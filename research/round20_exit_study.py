"""第 2 步第二十轮:底部放量阳线模式的卖出研究。(只用测算期 2016 至 2022 年)

要回答的问题:
  1. "拿 10 天"是不是真的最好?之前只和原版卖法比过,没有试过别的天数。
  2. 光头阴线、跌破支撑位,是不是好的止损点?
  3. 有没有比"阳线开盘价止损 + 拿 10 天"更好的卖法?

做法:把卖法拆成五个零件,每个零件几种选项,全部组合(1440 种),哪个条件先触发就按哪个卖。
  止损      无 / 收盘跌破信号阳线开盘价 / 收盘跌破信号阳线最低价 / 收盘跌破突破位(信号日最高价)
            / 收盘比买入价低 7% / 盘中跌破信号阳线最低价立刻卖(成交价 = min(开盘价, 最低价那个价位))
  K 线形态  无 / 光头阴线(开盘就是全天最高、收跌 2% 以上) / 放量阴线(量 ≥ 前 5 天均量 1.5 倍) / 两者任一
  跟踪      无 / 收盘破 5 日线 / 收盘破 10 日线 / 收盘比买入以来最高收盘价回落 8%
  止盈      无 / 涨到 +20% 全部卖 / +20%、+30% 各卖三分之一
  最长持有  3 / 5 / 10 / 20 / 40 天
  买入当天不能卖;收盘封死跌停顺延。成本 0.55%。

防止挑出巧合:卖法只看 2016 至 2018 年(前段)的全部交易来挑,2019 至 2022 年(后段)验证。
后段正好是模型的测试期,所以挑出来的卖法再拿去重新训练模型(只用个股和板块指标),和原来的 C 卖法比。

输出: docs/research/round20_exit_study.json
用法: python -m research.round20_exit_study
"""
from __future__ import annotations

import itertools
import json
import sys

import numpy as np
import pandas as pd

from pipeline import config as C
from pipeline.db import connect
from research.round12_two_board_confirm import COST, H, portfolio
from research.round18_bottom_model import PARAMS, STOCK, build_trades
from research.round19_bottom_model_robust import walk

K = 41  # 第 0 列是买入日,往后看 40 个交易日
SPLIT = 2019
STOCK_FEATS = [f for f in STOCK if f != "mkt_events"]
STOPS = ["无", "收盘破阳线开盘价", "收盘破阳线最低价", "收盘破突破位", "收盘亏 7%", "盘中破阳线最低价"]
PATS = ["无", "光头阴线", "放量阴线", "光头阴或放量阴"]
TRAILS = ["无", "破 5 日线", "破 10 日线", "从最高回落 8%"]
TPS = ["无", "+20% 全卖", "+20%/+30% 各卖三分之一"]
HOLDS = [3, 5, 10, 20, 40]
BIG = 99


def load_paths(T: pd.DataFrame, allow_holdout: bool = False, reason: str = "", stop=None, pad_end: bool = False) -> dict:
    """给每笔交易取买入日起 K 天的行情,全部除以买入价。样本到头取不满 K 天的丢掉;买入后退市的保留,按最后收盘价了结。

    默认只读测算期。allow_holdout / reason / stop 只给正式回测脚本用,含义同 build_trades。
    pad_end=True:数据到头时还没卖出的交易也保留,按数据最后一天的收盘价估值(当作那天卖出,照扣成本)。
    P["nreal"] 记每笔交易实际有几天行情;卖出日落在补出来的日子里,就说明到数据最后一天还没平仓。
    """
    stop = np.datetime64(pd.Timestamp(stop), "D") if stop is not None else H
    con = connect(allow_holdout, reason)
    con.execute(f"set temp_directory = '{(C.DATA / 'duck_tmp').as_posix()}'; set memory_limit = '1400MB'; set threads = 2")
    n = len(T)
    P = {k: np.full((n, K), np.nan, dtype=np.float32) for k in ("o", "h", "l", "c", "m5", "m10", "m20", "m30", "m60", "vr")}
    P["down"] = np.zeros((n, K), dtype=bool)
    P["dates"] = np.zeros((n, K), dtype="datetime64[D]")
    for k in ("open1", "low1", "trig", "pc0"):
        P[k] = np.full(n, np.nan, dtype=np.float32)
    ok = np.zeros(n, dtype=bool)
    P["nreal"] = np.full(n, K, dtype=np.int16)
    codes = sorted(T["code"].unique())
    by = {c: g for c, g in T.groupby("code", sort=False)}
    # 退市日期只用来给"已经买入的持仓"结算(事后记账),不参与任何买卖决定
    end = con.execute("select max(date) from bars").fetchone()[0]
    gone = dict(con.execute("select code, out_date from stocks where out_date is not null and out_date <= ? + interval 30 day", [end]).fetchall())
    for s in range(0, len(codes), 250):
        b = con.execute("""
            select date, code, open * coalesce(hfq_factor, 1) as ao, close * coalesce(hfq_factor, 1) as ac,
                   high * coalesce(hfq_factor, 1) as ah, low * coalesce(hfq_factor, 1) as al,
                   volume / coalesce(hfq_factor, 1) as av, is_limit_down
            from bars where code in (select unnest(?)) order by code, date
        """, [codes[s:s + 250]]).df()
        for c, g in b.groupby("code", sort=False):
            dates = g["date"].to_numpy().astype("datetime64[D]")
            ao, ac, ah, al = (g[x].to_numpy() for x in ("ao", "ac", "ah", "al"))
            acs, av = pd.Series(ac), pd.Series(g["av"].to_numpy())
            m5, m10 = acs.rolling(5).mean().to_numpy(), acs.rolling(10).mean().to_numpy()
            long_ma = {w: acs.rolling(w).mean().to_numpy() for w in (20, 30, 60)}
            vr = (av / av.rolling(5).mean().shift(1)).fillna(0).to_numpy()
            down = g["is_limit_down"].to_numpy()
            # 这只股票后来退市了(或被吸收合并):行情到头不是因为样本到头,持仓要按最后一个收盘价了结,不能把这笔交易丢掉
            delisted = c in gone and dates[-1] < np.datetime64(gone[c], "D")
            at_end = pad_end and dates[-1] >= np.datetime64(end, "D")   # 一直交易到数据最后一天
            for e in by[c].itertuples():
                it = int(np.searchsorted(dates, np.datetime64(e.buy_date, "D")))
                if it < 1 or it >= len(dates):
                    continue
                short = it + K > len(dates)
                if short and not (delisted or at_end):
                    continue                      # 样本到头,看不到完整的 K 天
                if short and it + 1 >= len(dates):
                    continue                      # 买入当天就是最后一天,T+1 卖不了,没法估
                if short:
                    P["nreal"][e.Index] = len(dates) - it
                if not short and dates[it + K - 1] >= stop:
                    continue
                buy = max(ao[it], ah[it - 1])
                i = e.Index

                def cut(a, fill=None):
                    """取买入日起 K 天;不够的(退市)用最后一个值补齐,补出来的日子等于按最后收盘价持有到卖出。"""
                    x = a[it:it + K]
                    if len(x) == K:
                        return x
                    pad = np.full(K - len(x), x[-1] if fill is None else fill, dtype=x.dtype)
                    return np.concatenate([x, pad])

                last_c = ac[-1]
                if short:
                    P["o"][i], P["h"][i], P["l"][i] = cut(ao, last_c) / buy, cut(ah, last_c) / buy, cut(al, last_c) / buy
                    P["c"][i] = cut(ac) / buy
                    P["m5"][i], P["m10"][i], P["vr"][i], P["down"][i] = cut(m5) / buy, cut(m10) / buy, cut(vr, 0.0), cut(down, False)
                    P["dates"][i] = cut(dates)    # 补出来的日期都记成最后一个交易日:卖出日 = 最后一个有行情的日子
                    for w in (20, 30, 60):
                        P[f"m{w}"][i] = cut(long_ma[w]) / buy
                else:
                    sl = slice(it, it + K)
                    P["o"][i], P["h"][i], P["l"][i], P["c"][i] = ao[sl] / buy, ah[sl] / buy, al[sl] / buy, ac[sl] / buy
                    P["m5"][i], P["m10"][i], P["vr"][i], P["down"][i], P["dates"][i] = m5[sl] / buy, m10[sl] / buy, vr[sl], down[sl], dates[sl]
                    for w in (20, 30, 60):
                        P[f"m{w}"][i] = long_ma[w][sl] / buy
                P["open1"][i], P["low1"][i], P["trig"][i], P["pc0"][i] = ao[it - 1] / buy, al[it - 1] / buy, ah[it - 1] / buy, ac[it - 1] / buy
                ok[i] = True
        del b
    con.close()
    P["ok"] = ok
    return P


def first(cond: np.ndarray) -> np.ndarray:
    """每行第一次满足条件是第几天(第 0 天不算);从没满足返回 BIG。"""
    cond = cond.copy()
    cond[:, 0] = False
    idx = cond.argmax(axis=1)
    idx[~cond.any(axis=1)] = BIG
    return idx


class Sim:
    def __init__(self, P: dict):
        o, h, l, c = P["o"], P["h"], P["l"], P["c"]
        self.o, self.c, self.n = o, c, len(c)
        self.rows = np.arange(self.n)
        pc = np.concatenate([P["pc0"][:, None], c[:, :-1]], axis=1)
        col = lambda v: v[:, None]  # noqa: E731
        self.stop_close = {"无": np.full(self.n, BIG), "收盘破阳线开盘价": first(c < col(P["open1"])), "收盘破阳线最低价": first(c < col(P["low1"])),
                           "收盘破突破位": first(c < col(P["trig"])), "收盘亏 7%": first(c < 0.93), "盘中破阳线最低价": np.full(self.n, BIG)}
        self.intra_k = first(l < col(P["low1"]))
        kk = np.minimum(self.intra_k, K - 1)
        self.intra_p = np.minimum(o[self.rows, kk], P["low1"])
        bald = ((h - o) / pc <= 0.003) & (c < o) & (c / pc - 1 <= -0.02)
        volyin = (P["vr"] >= 1.5) & (c < o) & (c < pc)
        self.pat = {"无": np.full(self.n, BIG), "光头阴线": first(bald), "放量阴线": first(volyin), "光头阴或放量阴": first(bald | volyin)}
        peak = np.maximum.accumulate(np.maximum(c, 1.0), axis=1)
        self.trail = {"无": np.full(self.n, BIG), "破 5 日线": first(c < P["m5"]), "破 10 日线": first(c < P["m10"]), "从最高回落 8%": first(c < peak * 0.92),
                      "破 20 日线": first(c < P["m20"]), "破 30 日线": first(c < P["m30"]), "破 60 日线": first(c < P["m60"])}
        self.tp = {}
        for lvl in (1.2, 1.3):
            k = first(h >= lvl)
            self.tp[lvl] = (k, np.maximum(o[self.rows, np.minimum(k, K - 1)], lvl))
        # 封死跌停顺延:nxt[i, k] = 从第 k 天起第一个不是跌停的日子
        nxt = np.empty((self.n, K), dtype=np.int16)
        nxt[:, K - 1] = K - 1
        for k in range(K - 2, -1, -1):
            nxt[:, k] = np.where(P["down"][:, k], nxt[:, k + 1], k)
        self.nxt = nxt
        self.bald_share = float(bald[:, 1:11].any(axis=1).mean())

    def run(self, stop: str, pat: str, trail: str, tp: str, hold: int) -> tuple[np.ndarray, np.ndarray]:
        e = np.minimum(np.minimum(self.stop_close[stop], self.pat[pat]), np.minimum(self.trail[trail], hold))
        day = self.nxt[self.rows, e].astype(np.int64)
        price = self.c[self.rows, day]
        if stop == "盘中破阳线最低价":
            hit = self.intra_k <= day
            day, price = np.where(hit, self.intra_k, day), np.where(hit, self.intra_p, price)
        if tp == "+20% 全卖":
            k, p = self.tp[1.2]
            hit = (k < day) | ((k == day) & ~((stop == "盘中破阳线最低价") & (self.intra_k == day)))
            day, price = np.where(hit, k, day), np.where(hit, p, price)
            return price - 1, day
        if tp.startswith("+20%/"):
            (k2, p2), (k3, p3) = self.tp[1.2], self.tp[1.3]
            ret = (np.where(k2 <= day, p2, price) + np.where(k3 <= day, p3, price) + price) / 3 - 1
            return ret, day
        return price - 1, day


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 330)
    pd.set_option("display.max_colwidth", 30)
    r, cal, _ = build_trades()
    T = r[r["exit"].str.startswith("C")].reset_index(drop=True)
    P = load_paths(T)
    keep = P["ok"]
    T = T[keep].reset_index(drop=True)
    P = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in P.items()}
    S = Sim(P)
    year = T["year"].to_numpy()
    early, late = year < SPLIT, year >= SPLIT
    print(f"交易 {len(T)} 笔(前段 2016 至 2018 年 {int(early.sum())} 笔,后段 2019 至 2022 年 {int(late.sum())} 笔)")

    # 原来的 C 卖法训练出的模型选中的交易(只用个股和板块指标,前 10% 门槛),用来看"选出来的那批票"上各卖法的表现
    base_ret, base_day = S.run("收盘破阳线开盘价", "无", "无", "无", 10)
    print(f"核对:本脚本算的 C 卖法收益和第十八轮的平均相差 {np.abs(base_ret - T['ret'].to_numpy()).mean():.5f}")
    dC = T.assign(ret=base_ret, sell_date=P["dates"][S.rows, base_day].astype("datetime64[ns]"))
    wC = walk(dC, STOCK_FEATS, PARAMS)
    sel_key = set(zip(wC[wC["q90"]]["code"], wC[wC["q90"]]["buy_date"]))
    picked = np.array([(c, d) in sel_key for c, d in zip(T["code"], T["buy_date"])])
    print(f"C 卖法模型选中 {int(picked.sum())} 笔")
    net = lambda x, m: round(float((x[m].mean() - COST) * 100), 2)  # noqa: E731

    # ---------- 一、只看拿几天 ----------
    rows = []
    for n in (1, 2, 3, 5, 8, 10, 15, 20, 30, 40):
        a, _ = S.run("无", "无", "无", "无", n)
        b, _ = S.run("收盘破阳线开盘价", "无", "无", "无", n)
        rows.append({"拿几天": n, "不止损:全部%": net(a, early | late), "不止损:模型选中%": net(a, picked),
                     "加阳线开盘价止损:全部%": net(b, early | late), "加止损:前段%": net(b, early), "加止损:后段%": net(b, late), "加止损:模型选中%": net(b, picked)})
    hold_tab = pd.DataFrame(rows)
    print("\n一、只改持有天数(每笔净收益):")
    print(hold_tab.to_string(index=False))

    # ---------- 二、全部组合 ----------
    grid = []
    for stop, pat, trail, tp, hold in itertools.product(STOPS, PATS, TRAILS, TPS, HOLDS):
        ret, day = S.run(stop, pat, trail, tp, hold)
        grid.append({"止损": stop, "形态": pat, "跟踪": trail, "止盈": tp, "最长持有": hold, "前段%": net(ret, early), "后段%": net(ret, late),
                     "模型选中%": net(ret, picked), "后段胜率%": round(float((ret[late] > COST).mean() * 100), 1),
                     "平均持有天数": round(float(day[late].mean()), 1),
                     **{str(y): net(ret, year == y) for y in (2019, 2020, 2021, 2022)}})
    g = pd.DataFrame(grid)
    print(f"\n二、共 {len(g)} 种卖法。前段为正 {int((g['前段%'] > 0).sum())} 种,后段为正 {int((g['后段%'] > 0).sum())} 种;"
          f"前段和后段的相关系数 {g['前段%'].corr(g['后段%']):.2f},前段和'模型选中'的相关系数 {g['前段%'].corr(g['模型选中%']):.2f}")
    print("每个零件各选项的平均表现(对其余零件的所有组合取平均):")
    marg = {}
    for col in ("止损", "形态", "跟踪", "止盈", "最长持有"):
        mt = g.groupby(col)[["前段%", "后段%", "模型选中%", "后段胜率%", "平均持有天数"]].mean().round(2).reset_index()
        marg[col] = mt.to_dict("records")
        print(mt.to_string(index=False), "\n")

    top = g.sort_values("前段%", ascending=False).head(10)
    print("按前段挑出的前 10 名,以及它们在后段和模型选中交易上的表现:")
    print(top.to_string(index=False))
    g["前段名次"] = g["前段%"].rank(ascending=False).astype(int)
    g["模型选中名次"] = g["模型选中%"].rank(ascending=False).astype(int)
    named = {"原来的 C(阳线开盘价止损 + 拿 10 天)": ("收盘破阳线开盘价", "无", "无", "无", 10),
             "你说的:光头阴 + 收盘破阳线最低价,最多 20 天": ("收盘破阳线最低价", "光头阴线", "无", "无", 20),
             "你说的:光头阴 + 收盘破突破位,最多 20 天": ("收盘破突破位", "光头阴线", "无", "无", 20),
             "只用光头阴,最多 20 天": ("无", "光头阴线", "无", "无", 20),
             "接近原版 A(分批止盈 + 放量阴 + 破 5 日线)": ("无", "放量阴线", "破 5 日线", "+20%/+30% 各卖三分之一", 40)}
    nrows = []
    for name, key in named.items():
        row = g[(g["止损"] == key[0]) & (g["形态"] == key[1]) & (g["跟踪"] == key[2]) & (g["止盈"] == key[3]) & (g["最长持有"] == key[4])].iloc[0]
        nrows.append({"卖法": name, **{k: row[k] for k in ("前段%", "后段%", "模型选中%", "后段胜率%", "平均持有天数", "前段名次", "模型选中名次")}})
    print(f"\n几种点名的卖法(名次是 {len(g)} 种里的第几):")
    print(pd.DataFrame(nrows).to_string(index=False))
    print(f"买入后 10 天内出现过光头阴线的交易占 {S.bald_share * 100:.1f}%")

    # ---------- 三、换卖法重新训练模型 ----------
    cands = dict(named)
    del cands["只用光头阴,最多 20 天"]
    for i, (_, row) in enumerate(top.head(2).iterrows(), 1):
        cands[f"前段第 {i} 名"] = (row["止损"], row["形态"], row["跟踪"], row["止盈"], int(row["最长持有"]))
    cal19 = [d for d in cal if d.year >= 2019]
    mrows = []
    for name, key in cands.items():
        ret, day = S.run(*key)
        d = T.assign(ret=ret, sell_date=P["dates"][S.rows, day].astype("datetime64[ns]"))
        w = wC if name.startswith("原来的 C") else walk(d, STOCK_FEATS, PARAMS)
        row = {"卖法": name, "零件": " | ".join(str(k) for k in key), "排序相关": round(w["pred"].corr(w["ret"], method="spearman"), 3)}
        for q in (85, 90, 95):
            gq = w[w[f"q{q}"]]
            row[f"前{100 - q}%:净收益%"] = round((gq["ret"].mean() - COST) * 100, 2) if len(gq) else None
        g10 = w[w["q90"]]
        ys = {str(y): round((gg["ret"].mean() - COST) * 100, 2) for y, gg in g10.groupby("year")}
        pf = portfolio(g10, cal19) if len(g10) else {}
        row |= {"前10%:笔数": len(g10), "前10%:胜率%": round((g10["ret"] > COST).mean() * 100, 1), "前10%:中位数%": round((g10["ret"].median() - COST) * 100, 2),
                **ys, "为正年数": sum(v > 0 for v in ys.values()), "加0.2%滑点%": round((g10["ret"].mean() - COST - 0.002) * 100, 2),
                "账户累计%": pf.get("累计%"), "账户最大回撤%": pf.get("最大回撤%")}
        mrows.append(row)
    mt = pd.DataFrame(mrows)
    print("\n三、换卖法后重新训练模型(只用个股和板块指标,逐年滚动 2019 至 2022):")
    print(mt.to_string(index=False))

    (C.ROOT / "docs" / "research" / "round20_exit_study.json").write_text(json.dumps(
        {"trades": int(len(T)), "hold_days": rows, "n_exits": int(len(g)), "marginals": marg, "top10_by_early": top.to_dict("records"),
         "named": nrows, "bald_yin_share_10d": round(S.bald_share * 100, 1), "retrained": mrows}, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
