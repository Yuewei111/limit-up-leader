"""模拟账户(需求文档第 5 节)。测算期研究、回测期验证、上线后的每日运行都用这一套规则。

规则:
  信号      当天收盘后生成名单
  买入      下一个交易日按开盘价买入;开盘即涨停或停牌记为买入失败,不追
  卖出      连板不破一直拿;哪天收盘没封住涨停(断板),当天尾盘按收盘价卖出。
            买入当天不能卖(T+1),所以买入当天没封住的,顺延到下一个交易日尾盘再看:封住就继续拿,没封住就卖。
            收盘封死跌停或停牌卖不掉的,同样顺延到下一个交易日尾盘。
            (需求文档原规则是"断板的下一个交易日开盘卖",2026-11-11 按用户意见改为尾盘卖;
             原规则仍可用 sell_rule="next_open" 跑出来做对比。)
            用日线模拟时,"尾盘"按收盘价成交:实际操作是收盘前几分钟看是否封住再决定,和收盘价有少量偏差。
  仓位      每只占总资金的 20%,最多同时持有 5 只;同一天先卖后买
  情绪开关  信号当天情绪为"冷"时不开新仓(可关)
  成本      佣金买卖各万分之 2.5,卖出收印花税,滑点单边 0.2%

持仓期间遇到分红送股,用复权因子把持股数等比例放大(相当于分红再投入),不单独记现金分红。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pipeline import config as C


@dataclass
class Position:
    code: str
    shares: float
    buy_date: object
    buy_price: float
    cost: float          # 买入总花费(含佣金)
    factor: float        # 买入当天的复权因子
    last_value: float    # 最近一次按收盘价估的市值
    signal_date: object = None
    sell_flag: bool = False
    fails: list = field(default_factory=list)


class Bars:
    """按股票存日线,支持 (code, date) 查询。bars 需要的列见 COLS。"""
    COLS = ["open", "close", "hfq_factor", "limit_c", "is_limit_up", "open_at_limit", "open_at_down", "is_limit_down"]

    def __init__(self, bars: pd.DataFrame):
        self.by_code = {}
        if "is_limit_down" not in bars.columns:
            bars = bars.assign(is_limit_down=False)
        for code, g in bars.sort_values(["code", "date"]).groupby("code", sort=False):
            self.by_code[code] = (g["date"].to_numpy(), {c: g[c].to_numpy() for c in self.COLS})

    def get(self, code: str, date) -> dict | None:
        item = self.by_code.get(code)
        if item is None:
            return None
        dates, cols = item
        i = np.searchsorted(dates, date)
        if i >= len(dates) or dates[i] != date:
            return None
        return {c: cols[c][i] for c in self.COLS}

    def gone_after(self, code: str, date) -> bool:
        """这只股票在 date 之后是不是再也没有行情了(退市或被吸收合并)。"""
        item = self.by_code.get(code)
        return item is None or len(item[0]) == 0 or item[0][-1] < date


def stamp_duty(date) -> float:
    return C.STAMP_DUTY_NEW if pd.Timestamp(date) >= pd.Timestamp(C.STAMP_DUTY_CUT_DATE) else C.STAMP_DUTY_OLD


def run(picks: pd.DataFrame, bars: pd.DataFrame, calendar: list, tiers: dict | None = None,
        use_gate: bool = True, sell_rule: str | None = None,
        position_pct: float | None = None, max_positions: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    picks     列 date, code, rank:date 是信号日(当天收盘后生成),rank 从 1 起
    bars      列 date, code + Bars.COLS,要覆盖名单里的股票在整个区间的日线
    calendar  区间内全部交易日,升序
    tiers     {信号日: "冷"/"温"/"热"}
    sell_rule "break_close" 断板当天尾盘卖(默认,见 config.SELL_RULE);"next_open" 断板的下一个交易日开盘卖
    返回 (每日净值表, 交易记录表)
    """
    sell_rule = sell_rule or C.SELL_RULE
    position_pct = C.POSITION_PCT if position_pct is None else position_pct      # 研究里试别的仓位时才传
    max_positions = C.MAX_POSITIONS if max_positions is None else max_positions
    B = Bars(bars)
    by_day = {d: g.sort_values("rank")["code"].tolist() for d, g in picks.groupby("date")}
    cash = float(C.INITIAL_CASH)
    pos: dict[str, Position] = {}
    equity_prev = cash
    daily, trades = [], []

    def sell(p: Position, d, b: dict, raw_price: float, when: str) -> float:
        shares = p.shares * (b["hfq_factor"] / p.factor if p.factor and b["hfq_factor"] else 1.0)
        price = raw_price * (1 - C.SLIPPAGE)
        proceeds = shares * price * (1 - C.COMMISSION - stamp_duty(d))
        trades.append({"code": p.code, "signal_date": p.signal_date,
                       "buy_date": p.buy_date, "buy_price": round(p.buy_price, 3), "sell_date": d, "sell_at": when,
                       "sell_price": round(price, 3), "cost": round(p.cost, 2), "proceeds": round(proceeds, 2),
                       "pnl": round(proceeds - p.cost, 2), "ret": proceeds / p.cost - 1, "status": "已卖出",
                       "note": ";".join(f"{x[0]} 卖出失败({x[1]})" for x in p.fails)})
        del pos[p.code]
        return proceeds

    for k, d in enumerate(calendar):
        # 1. 开盘:先卖(只有"次日开盘卖"的规则才会走到这里)
        for code in list(pos):
            p = pos[code]
            if not p.sell_flag:
                continue
            b = B.get(code, d)
            if b is None:
                p.fails.append((d, "停牌")); continue
            if b["open_at_down"]:
                p.fails.append((d, "开盘跌停")); continue
            cash += sell(p, d, b, b["open"], "开盘")

        # 2. 开盘:再买(名单来自上一个交易日)
        if k > 0:
            sig = calendar[k - 1]
            names = by_day.get(sig, [])
            cold = use_gate and tiers is not None and tiers.get(sig) == "冷"
            for code in names:
                why = None
                b = B.get(code, d)
                if cold:
                    why = "情绪为冷,不开新仓"
                elif code in pos:
                    why = "已持有"
                elif len(pos) >= max_positions:
                    why = "仓位已满"
                elif b is None:
                    why = "停牌"
                elif b["open_at_limit"]:
                    why = "开盘即涨停"
                else:
                    price = min(b["open"] * (1 + C.SLIPPAGE), b["limit_c"] / 100)
                    budget = min(position_pct * equity_prev, cash)
                    shares = int(budget / (price * (1 + C.COMMISSION)) // C.LOT) * C.LOT
                    if shares <= 0:
                        why = "资金不足"
                    else:
                        cost = shares * price * (1 + C.COMMISSION)
                        cash -= cost
                        pos[code] = Position(code, shares, d, price, cost, b["hfq_factor"], shares * price, sig)
                if why:
                    trades.append({"code": code, "signal_date": sig, "buy_date": d, "status": "买入失败", "note": why})

        # 3. 收盘:估值;没涨停就卖
        for code in list(pos):
            p = pos[code]
            b = B.get(code, d)
            if b is None:
                # 行情再也不会有了(退市或被吸收合并):按最后一次估的市值结算,不再扣费用,免得资金被永久占住。
                # 普通停牌:市值不变,也不触发卖出。只在整个日历的最后一段才可能误判,那时本来也该按市值算。
                if B.gone_after(code, d):
                    trades.append({"code": p.code, "signal_date": p.signal_date, "buy_date": p.buy_date, "buy_price": round(p.buy_price, 3),
                                   "sell_date": d, "sell_at": "退市结算", "sell_price": None, "cost": round(p.cost, 2),
                                   "proceeds": round(p.last_value, 2), "pnl": round(p.last_value - p.cost, 2), "ret": p.last_value / p.cost - 1,
                                   "status": "已卖出", "note": "股票不再交易,按最后收盘价结算"})
                    cash += p.last_value
                    del pos[code]
                continue
            shares = p.shares * (b["hfq_factor"] / p.factor if p.factor and b["hfq_factor"] else 1.0)
            p.last_value = shares * b["close"]
            if b["is_limit_up"]:
                continue
            if sell_rule == "next_open":
                p.sell_flag = True
            elif p.buy_date == d:
                pass  # T+1:买入当天不能卖,明天尾盘再看
            elif b["is_limit_down"]:
                p.fails.append((d, "收盘跌停"))  # 封死跌停卖不掉,明天尾盘再看
            else:
                cash += sell(p, d, b, b["close"], "尾盘")
        equity = cash + sum(p.last_value for p in pos.values())
        daily.append({"date": d, "equity": equity, "cash": cash, "n_pos": len(pos)})
        equity_prev = equity

    for p in pos.values():  # 区间结束时还没卖的
        trades.append({"code": p.code, "signal_date": p.signal_date, "buy_date": p.buy_date, "buy_price": round(p.buy_price, 3), "cost": round(p.cost, 2),
                       "status": "持有中", "note": ""})
    return pd.DataFrame(daily), pd.DataFrame(trades)


def summarize(daily: pd.DataFrame, trades: pd.DataFrame) -> dict:
    eq = daily["equity"]
    peak = eq.cummax()
    done = trades[trades["status"] == "已卖出"] if len(trades) else trades
    fails = trades[trades["status"] == "买入失败"] if len(trades) else trades
    years = len(daily) / 244
    total = eq.iloc[-1] / C.INITIAL_CASH - 1
    return {
        "累计收益%": round(total * 100, 2),
        "年化收益%": round(((1 + total) ** (1 / years) - 1) * 100, 2) if years > 0 and total > -1 else None,
        "最大回撤%": round(((eq / peak - 1).min()) * 100, 2),
        "交易笔数": int(len(done)),
        "胜率%": round((done["pnl"] > 0).mean() * 100, 2) if len(done) else None,
        "平均每笔收益%": round(done["ret"].mean() * 100, 3) if len(done) else None,
        "平均每笔盈亏元": round(done["pnl"].mean(), 0) if len(done) else None,
        "买入失败次数": int(len(fails)),
        "其中开盘即涨停": int((fails["note"] == "开盘即涨停").sum()) if len(fails) else 0,
        "空仓天数占比%": round((daily["n_pos"] == 0).mean() * 100, 2),
    }
