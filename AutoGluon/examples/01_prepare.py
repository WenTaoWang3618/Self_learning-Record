"""从仓库根目录运行：python examples/01_prepare.py"""
from pathlib import Path
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

out = Path("run")
out.mkdir(exist_ok=True)
d = load_breast_cancer(as_frame=True)
assert list(d.target_names) == ["malignant", "benign"]
df = d.data.assign(malignant=(d.target == 0).astype(int))
train, test = train_test_split(df, test_size=0.2, stratify=df.malignant, random_state=42)
assert train.index.intersection(test.index).empty
for name, part in [("train", train), ("test", test)]:
    part.to_csv(out / f"{name}.csv", index=False)
    print(name, len(part), "malignant:", part.malignant.sum())
