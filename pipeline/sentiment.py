"""情绪温度计:把每天的市场指标合成一个 0 到 100 的分数,并分冷、温、热三档。

做法:六个分项各自和"过去 250 个交易日的自己"比,算出今天排在什么位置(0 到 1),
方向统一成"越大越热",取平均再乘 100。只用当天及以前的数据,不会用到未来。

  涨停家数 n_up                越多越热
  跌停家数 n_down              越多越冷
  最高连板数 max_streak        越高越热
  昨日涨停股今日平均收益        越高越热
  昨日涨停股今日连板率          越高越热
  炸板比例 broken_ratio        越高越冷

为什么用"和过去一年比的位置"而不是固定数值:市场的股票总数、活跃程度一直在变,
2016 年的 50 家涨停和 2022 年的 50 家涨停不是一回事。
"""
from __future__ import annotations

import pandas as pd

from pipeline.config import SENTIMENT_COLD_BELOW, SENTIMENT_HOT_FROM, SENTIMENT_WINDOW

COMPONENTS = {  # 列名: 方向(+1 越大越热,-1 越大越冷)
    "n_up": 1, "n_down": -1, "max_streak": 1, "prev_up_ret": 1, "prev_up_cont": 1, "broken_ratio": -1,
}


def add_sentiment(market: pd.DataFrame) -> pd.DataFrame:
    """market: 按日期升序、每天一行。返回增加了各分项位置、sentiment、tier 的副本。"""
    m = market.sort_values("date").reset_index(drop=True).copy()
    parts = []
    for col, sign in COMPONENTS.items():
        # 今天的值在最近 250 天(含今天)里排第几,换成 0 到 1
        pct = m[col].rolling(SENTIMENT_WINDOW, min_periods=60).rank(pct=True)
        m[f"pct_{col}"] = pct if sign > 0 else 1 - pct
        parts.append(f"pct_{col}")
    m["sentiment"] = (m[parts].mean(axis=1, skipna=False) * 100).round(1)
    m["tier"] = pd.cut(m["sentiment"], [-1, SENTIMENT_COLD_BELOW, SENTIMENT_HOT_FROM, 101],
                       labels=["冷", "温", "热"], right=False).astype(object)
    return m
