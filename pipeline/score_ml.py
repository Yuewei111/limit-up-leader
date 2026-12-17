"""机器学习版:用涨停样本训练一个分类模型,输出"次日收盘仍涨停"的概率。

模型:梯度提升树(scikit-learn 的 HistGradientBoostingClassifier)。
选它的原因:能自己处理缺失值和指标之间的搭配关系(比如"高位 + 放量"),不需要先把指标标准化。
参数取得偏保守(树浅、叶子大、学习率低),因为样本只有几万个,而且行情规律不稳定,宁可欠拟合。
参数是事先定的,没有在测算期里反复调。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

FEATURES_V1 = [
    # 个股
    "streak", "is_one_word", "open_at_limit", "turnover", "turn_ratio", "float_mv", "amt_ratio", "amplitude",
    "ret5", "ret10", "ret20", "ret60", "ups20", "brokens20", "close", "is_mkt_top", "is_sec_top", "sec_rank",
    # 板块
    "sec_n_up", "sec_up_share", "sec_ret5", "sec_ret20", "l2_n_up",
    # 市场情绪
    "n_up", "n_down", "max_streak", "prev_up_ret", "prev_up_cont", "broken_ratio", "n_streak2", "adv_ratio",
]
# 第二轮挖的因子:身位、卡位、板块接力、形态、高位亏钱效应
FEATURES_NEW = [
    "gap_to_top", "n_tier", "n_higher", "promo_rate", "is_sole_tier",
    "seal_rank_tier", "seal_rank_mkt",
    "sec_max_streak", "gap_to_sec_top", "sec_n_same", "sec_n_up_prev", "sec_n_up_chg", "sec_up_days5", "sec_leader_adv",
    "is_follower", "l2_max_streak", "is_l2_top",
    "gap_open", "low_ret", "pos250", "pos60", "ups250", "peak20", "turn_vs_prev", "ups10_other", "is_rebound",
    "top_prev_ret", "top_prev_cont", "n_up_ratio5", "max_streak_chg", "prev_up_ret_ma3",
]
FEATURES = FEATURES_V1 + FEATURES_NEW
PARAMS = dict(max_depth=4, learning_rate=0.05, max_iter=300, min_samples_leaf=200, l2_regularization=1.0, random_state=0)


def matrix(df: pd.DataFrame, cols: list[str] | None = None) -> np.ndarray:
    return df[cols or FEATURES].astype(float).to_numpy()


class MLScorer:
    def __init__(self, cols: list[str] | None = None):
        self.cols = cols or FEATURES

    def fit(self, df: pd.DataFrame, target: str = "hit") -> "MLScorer":
        self.model = HistGradientBoostingClassifier(**PARAMS).fit(matrix(df, self.cols), df[target].astype(int).to_numpy())
        p = self.prob(df)
        self.grid = np.quantile(p, np.linspace(0, 1, 101))
        return self

    def prob(self, df: pd.DataFrame) -> np.ndarray:
        """连板概率。"""
        return self.model.predict_proba(matrix(df, self.cols))[:, 1]

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """0 到 100 的龙头评分:这个概率在训练样本里超过了百分之多少的涨停股。"""
        return np.clip(np.searchsorted(self.grid, self.prob(df), side="right") - 1, 0, 100).astype(float)
