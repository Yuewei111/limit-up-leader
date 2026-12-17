"""集中放路径和日期切分。后续的持仓数、情绪阈值、费率等参数也加在这里。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARCHIVE_RAW = ROOT / "archive" / "raw"
DB_PATH = DATA / "ltdb.duckdb"

# 时间切分(需求文档第 4 节)
RESEARCH_START = "2016-01-01"   # 测算期起点
HOLDOUT_START = "2023-01-01"    # 回测期起点;研究阶段默认读不到这一天及以后的数据
HOLDOUT_END = "2026-10-31"

MIN_LISTED_DAYS = 365           # 上市满一年才纳入
POST_ST_EXCLUDE_DAYS = 60       # 最近这么多个交易日内戴过 ST 帽子的不纳入(挡住退市整理期;只用当时看得到的信息)
MIN_PRICE = 1.0                 # 收盘价低于这个数(元)的不纳入:连续 20 天低于 1 元会被强制退市

# 情绪温度计
SENTIMENT_WINDOW = 250          # 和过去多少个交易日比
SENTIMENT_COLD_BELOW = 35       # 低于这个分数为"冷"
SENTIMENT_HOT_FROM = 65         # 达到这个分数为"热"

# 每日名单与模拟账户(需求文档第 5 节)
MAX_PICKS = 5                   # 每天最多选几只
MIN_SCORE = 80                  # 评分不低于这个数才进名单(超过训练样本里 80% 的涨停股)
MAX_POSITIONS = 5               # 最多同时持有几只
POSITION_PCT = 0.20             # 每只占总资金的比例
INITIAL_CASH = 1_000_000        # 初始资金(元)
COMMISSION = 0.00025            # 佣金,买卖各收
SLIPPAGE = 0.002                # 滑点,单边
STAMP_DUTY_OLD = 0.001          # 印花税,卖出时收;2023-08-28 起减半
STAMP_DUTY_NEW = 0.0005
STAMP_DUTY_CUT_DATE = "2023-08-28"
LOT = 100                       # 一手 100 股
SELL_RULE = "break_close"       # 断板当天尾盘卖;"next_open" = 断板的下一个交易日开盘卖(需求文档原规则)
