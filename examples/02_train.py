"""运行：python examples/02_train.py；不读取测试集。"""
from pathlib import Path
import pandas as pd
from autogluon.tabular import TabularPredictor

out = Path("run")
if (out / "model").exists():
    raise SystemExit("run/model 已存在。请归档 run/ 后从 01 重新开始。")
train = pd.read_csv(out / "train.csv")
p = TabularPredictor(label="malignant", positive_class=1, problem_type="binary",
                     eval_metric="roc_auc", path=str(out / "model"))
p.fit(train, presets="medium", hyperparameters={"RF": {}, "XT": {}},
      holdout_frac=0.2, time_limit=120, num_cpus=1, num_gpus=0)
board = p.leaderboard(silent=True)[["model", "score_val", "fit_time"]]
board.to_csv(out / "validation.csv", index=False)
print(board.to_string(index=False))
probe = train.drop(columns="malignant").head(10)
p.predict_proba(probe)[1].to_csv(out / "probe.csv", index=False, header=["p"])
