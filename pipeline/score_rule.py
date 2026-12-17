"""规则打分版:每个指标按历史表现给分,加总排序。

fit(训练样本):
  每个指标把训练样本按取值分成 5 组(是/否类指标分 2 组),
  每组的分数 = 这组的历史连板率 − 全体平均连板率(单位:百分点)。
  比如"连板数 ≥ 3"这组历史连板率 45%,平均 22%,那么落在这组就得 +23 分。
score(当天样本):
  每只股票把各指标的得分加起来得到原始总分,再换算成 0 到 100:
  表示这个总分在训练样本里超过了百分之多少的涨停股。

好处是每一分都能解释:点开一只股票,可以看到它在每个指标上落在哪一组、得了几分。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 参与打分的指标(测算期检验结论为"有用"的;同一类里相关性很高的只留代表)
NUMERIC = ["streak", "ret5", "ret20", "ret60", "ups20", "turnover", "turn_ratio", "amt_ratio", "amplitude", "float_mv",
           "max_streak", "n_streak2", "prev_up_cont", "sec_ret5"]
BOOLEAN = ["is_one_word", "open_at_limit", "is_mkt_top"]
# 取值是整数、又集中在小数字上的指标,按分位数切会把高位挤成一组,所以手工指定分组边界
CUSTOM_EDGES = {"streak": [2, 3, 4, 5], "ups20": [1, 2, 3, 5]}  # 连板数: 1 / 2 / 3 / 4 / 5 及以上
MIN_BIN = 200 # 一组少于这么多训练样本时,分数向 0 收缩,避免小样本的偶然结果


class RuleScorer:
    def fit(self, df: pd.DataFrame, target: str = "hit") -> "RuleScorer":
        y = df[target].astype(float)
        self.base = float(y.mean())
        self.tables: dict[str, dict] = {}
        for col in NUMERIC:
            x = df[col].astype(float)
            if col in CUSTOM_EDGES:
                edges = np.array(CUSTOM_EDGES[col], dtype=float)
            elif x.nunique() <= 6:
                edges = np.unique(x.dropna())[1:].astype(float)  # 取值很少:每个值一组
                edges = edges - 1e-9
            else:
                edges = np.unique(np.nanquantile(x, [0.2, 0.4, 0.6, 0.8]))
            b = self._bin(x, edges)
            self.tables[col] = {"edges": edges.tolist(), "points": self._points(b, y, len(edges) + 2)}
        for col in BOOLEAN:
            b = df[col].map({False: 0, True: 1}).fillna(2).astype(int)
            self.tables[col] = {"edges": None, "points": self._points(b, y, 3)}
        raw = self.raw(df)
        self.grid = np.quantile(raw, np.linspace(0, 1, 101))  # 训练样本总分的 0 到 100 分位
        return self

    @staticmethod
    def _bin(x: pd.Series, edges: np.ndarray) -> np.ndarray:
        b = np.searchsorted(edges, x.to_numpy(dtype=float), side="right")
        return np.where(np.isnan(x.to_numpy(dtype=float)), len(edges) + 1, b)  # 最后一组留给缺失值

    def _points(self, b, y: pd.Series, n: int) -> list[float]:
        g = pd.DataFrame({"b": np.asarray(b), "y": y.to_numpy()}).groupby("b")["y"].agg(["mean", "size"])
        pts = []
        for i in range(n):
            if i in g.index:
                m, s = g.loc[i, "mean"], g.loc[i, "size"]
                pts.append(float((m - self.base) * 100 * s / (s + MIN_BIN)))
            else:
                pts.append(0.0)
        return pts

    def detail(self, df: pd.DataFrame) -> pd.DataFrame:
        """每只股票每个指标的得分(百分点)。"""
        out = {}
        for col, t in self.tables.items():
            if t["edges"] is None:
                b = df[col].map({False: 0, True: 1}).fillna(2).astype(int).to_numpy()
            else:
                b = self._bin(df[col].astype(float), np.array(t["edges"]))
            out[col] = np.array(t["points"])[b]
        return pd.DataFrame(out, index=df.index)

    def raw(self, df: pd.DataFrame) -> np.ndarray:
        return self.detail(df).sum(axis=1).to_numpy()

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """0 到 100 的龙头评分。"""
        return np.clip(np.searchsorted(self.grid, self.raw(df), side="right") - 1, 0, 100).astype(float)

    def to_dict(self) -> dict:
        return {"base": self.base, "tables": self.tables, "grid": self.grid.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "RuleScorer":
        s = cls()
        s.base, s.tables, s.grid = d["base"], d["tables"], np.array(d["grid"])
        return s
