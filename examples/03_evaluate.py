"""运行：python examples/03_evaluate.py；仅加载自己训练的模型。"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from autogluon.tabular import TabularPredictor

out = Path("run")
p = TabularPredictor.load(str(out / "model"))
train = pd.read_csv(out / "train.csv")
probe = train.drop(columns="malignant").head(10)
np.testing.assert_allclose(p.predict_proba(probe)[1], pd.read_csv(out / "probe.csv").p,
                           rtol=0, atol=1e-12)
test = pd.read_csv(out / "test.csv")
y = test.pop("malignant")
prob = p.predict_proba(test)[1]
pred = (prob >= 0.5).astype(int)
baseline = np.repeat(train.malignant.mode().iat[0], len(y))
tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
report = dict(n=len(y), threshold=0.5, auc=roc_auc_score(y, prob),
              accuracy=accuracy_score(y, pred), baseline_accuracy=accuracy_score(y, baseline),
              tn=tn, fp=fp, fn=fn, tp=tp, reload_check="passed")
pd.DataFrame(dict(observed=y, p_malignant=prob, predicted=pred)).to_csv(
    out / "predictions.csv", index=False)
text = json.dumps(report, indent=2)
(out / "metrics.json").write_text(text + "\n", encoding="utf-8")
print(text)
