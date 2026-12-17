"""定稿:用测算期(2016 至 2022 年)的全部样本,把两个版本各训练一次并存盘。

存下来的模型之后不再改动:回测期验证和上线后的每日运行都读这两个文件。
  models/rule_v1.json    规则打分版(每个指标的分组边界和分数,纯文本,可以直接打开看)
  models/ml_v1.joblib    机器学习版
  models/meta_v1.json    训练时间、样本范围、样本数、指标列表、文件校验值

用法: python -m pipeline.train_final
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime

import joblib
import pandas as pd

from pipeline import config as C
from pipeline.db import connect
from pipeline.score_ml import FEATURES, PARAMS, MLScorer
from pipeline.score_rule import BOOLEAN, NUMERIC, RuleScorer

MODELS = C.ROOT / "models"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    con = connect()  # 默认读不到回测期
    f = con.execute(f"select * from features where date >= date '{C.RESEARCH_START}' and hit is not null order by date, code").df()
    con.close()
    f["hit"] = f["hit"].astype(int)
    assert pd.to_datetime(f["date"]).max() < pd.Timestamp(C.HOLDOUT_START), "训练样本里混进了回测期数据"

    rule = RuleScorer().fit(f)
    ml = MLScorer().fit(f)
    MODELS.mkdir(exist_ok=True)
    (MODELS / "rule_v1.json").write_text(json.dumps(rule.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
    joblib.dump({"model": ml.model, "grid": ml.grid, "cols": ml.cols}, MODELS / "ml_v1.joblib")

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "train_range": [str(f["date"].min())[:10], str(f["date"].max())[:10]],
        "n_samples": int(len(f)), "base_hit_rate": round(float(f["hit"].mean()), 4),
        "rule_indicators": NUMERIC + BOOLEAN, "ml_features": FEATURES, "ml_params": PARAMS,
        "min_score": C.MIN_SCORE, "max_picks": C.MAX_PICKS, "sell_rule": C.SELL_RULE,
        "sha256": {"rule_v1.json": sha(MODELS / "rule_v1.json"), "ml_v1.joblib": sha(MODELS / "ml_v1.joblib")},
    }
    (MODELS / "meta_v1.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k not in ("ml_features", "rule_indicators")}, ensure_ascii=False, indent=2))
    return 0


def load_models() -> tuple[RuleScorer, MLScorer]:
    rule = RuleScorer.from_dict(json.loads((MODELS / "rule_v1.json").read_text(encoding="utf-8")))
    d = joblib.load(MODELS / "ml_v1.joblib")
    ml = MLScorer(d["cols"])
    ml.model, ml.grid = d["model"], d["grid"]
    return rule, ml


if __name__ == "__main__":
    raise SystemExit(main())
