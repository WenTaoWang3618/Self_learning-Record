# AutoGluon 中文实战：从细胞核形态预测样本类别

**读完能做什么：** 从本地公开数据生成训练表，训练并比较两个树模型，在新进程中重载最佳预测器，最后解释一张混淆矩阵。不需要 GPU，不下载原始图像。示例用 Python 3.11.13、AutoGluon Tabular 1.6.3 在 Linux CPU 上实测；不是临床诊断流程。

## 1. 为什么用 AutoGluon，而不是直接挑一个算法？

用单个 scikit-learn 分类器时，你通常自己决定预处理、候选模型和比较方式。AutoGluon 的表格预测器把这些步骤组织到同一个接口：指定目标列，用 `fit` 训练，读验证排行榜，最后用保存的整套预测器推断。它也提供多模态与时间序列接口；原始显微图与未来时间点预测不在本教程范围内。[1, 2]

直觉上，可以把它看作在同一次内部考核中比较多个阅片者：随机森林和极端随机树分别打分，加权集成再学习怎样组合两份分数。**训练表之外还要留一份未参与考核的试卷。** 否则，验证集既用于选优又用于宣称最终性能，成绩会偏乐观。

## 2. 安装、运行与文件位置

先安装 Python 3.11 与 [uv](https://docs.astral.sh/uv/)。在解压后的仓库根目录运行；`uv run --no-project --python .venv` 指向该目录的环境，不要求系统已有同版本的库。

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv -r requirements.txt
uv run --no-project --python .venv python examples/01_prepare.py
uv run --no-project --python .venv python examples/02_train.py
uv run --no-project --python .venv python examples/03_evaluate.py
```

`requirements.txt` 固定本次实测包版本。无需另装完整 `autogluon` 或 PyTorch。`run/` 为本地生成目录；`reference/` 仅含本次实测的汇总，用于对照。若要重新训练，先把旧 `run/` 改名归档，再从 01 开始。

## 3. 数据与划分：先认正类，再碰模型

Wisconsin Diagnostic Breast Cancer 来自乳腺肿块细针抽吸图像的细胞核测量。输入不是切片，而是已经提取的 30 个数值特征，包括半径、纹理、面积等。特征描述和原始数据入口见 [scikit-learn 数据页](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)。569 份样本中恶性 212、良性 357。[3]

`01_prepare.py` 先检查类别名称，再把原始 `target=0` 转为 `malignant=1`，**不把旧 target 当作特征保留**。用种子 42 按标签分层留出 20%，训练部分 455 份（恶性 170），测试部分 114 份（恶性 42）。ID 不入模。本例只说明这一份数据的行级划分，不声称做了跨中心验证。

## 4. 训练、选模与核心参数

打开 `examples/02_train.py`。`TabularPredictor(label="malignant", positive_class=1, problem_type="binary", eval_metric="roc_auc", ...)` 指定了任务、正类和按什么评选模型。训练时传入的数据含标签；预测时输入删掉标签。`fit` 的选择如下：

| 本例参数 | 为什么这么设 | 改动的代价 |
|---|---|---|
| `presets="medium"`；`hyperparameters={"RF": {}, "XT": {}}` | 快速跑通，仅允许随机森林和极端随机树作为基础候选 | 增加模型可能有益，但需更多依赖、时间，且不保证改善泛化 |
| `holdout_frac=0.2` | 从 455 份内部取 91 份验证，余下 364 份拟合基础模型 | 验证太小，排名易波动；不是最终测试集 |
| `time_limit=120` | 给训练约两分钟预算，不是必须等满两分钟 | 太短时可能来不及训练所有候选 |
| `num_cpus=1, num_gpus=0` | 使示例不靠显卡或大量并行 | 更大的数据需重新测量资源和训练时间 |

**本次验证排行榜**（`score_val` 越大越好，因为选择的是 ROC-AUC）：

| 模型 | score_val | fit_time（秒，约） |
|---|---:|---:|
| WeightedEnsemble_L2 | 0.9840 | 1.39 |
| ExtraTrees | 0.9837 | 0.69 |
| RandomForest | 0.9783 | 0.69 |

`fit_time` 是该行模型及推断所依赖模型的训练时间，不能把三行相加当作总耗时。本次加权集成中 ExtraTrees 权重约 0.833，RandomForest 约 0.167；它比最好的单模型只高约 0.0003，不足以证明普遍优势。AutoGluon 日志记录训练约 1.95 秒，模型目录约 2.5 MiB；安装、解释器启动、数据读取不在该训练时间内。

## 5. 重载、预测与结果解读

`03_evaluate.py` 在独立进程中调用 `TabularPredictor.load("run/model")`。先用训练表前 10 行与保存前记录的概率作对照：绝对误差容许 `1e-12`，本次通过。这个检查发现的是保存或加载问题，**不是**性能验证。只加载可信来源的模型目录，不要从陌生来源加载序列化模型。

随后在 114 份留出样本上取 `predict_proba(X)[1]`。`[1]` 是概率表的**列名**，指恶性，无须靠列位置猜测。设分数 ≥0.5 为恶性，本次观察如下：

| 真实 \ 预测 | 良性 | 恶性 |
|---|---:|---:|
| 良性 | TN = 72 | FP = 0 |
| 恶性 | FN = 4 | TP = 38 |

- **ROC-AUC 0.9974**：度量排序而非某一阈值下的命中率。不能解释成模型给出的概率已校准。
- **准确率 110/114 = 96.5%**；训练集多数类基线恒猜良性，为 72/114 = 63.2%。
- **灵敏度 38/42 = 90.5%，特异度 72/72 = 100%。** 此处没有观察到误报，不代表新队列没有误报。更重视漏判时，可在独立验证数据上选定阈值，再锁定并评估；不要用这 114 个测试标签反复选阈值。

## 6. 运行完应该看到什么？

| 本地输出 | 怎样阅读 |
|---|---|
| `run/train.csv`、`run/test.csv` | 每行一份样本；30 个特征加目标 `malignant`，没有患者身份信息列 |
| `run/model/` | 整个目录共同构成预测器，不能只拷一个权重文件 |
| `run/validation.csv` | `model`、`score_val`、`fit_time`：候选名、验证 AUC、训练秒数 |
| `run/probe.csv` | 训练表前 10 行的恶性概率，仅供重载检查 |
| `run/predictions.csv` | `observed` 实际标签，`p_malignant` 恶性分数，`predicted` 为按 ≥0.5 判定的标签 |
| `run/metrics.json` | 测试样本数、阈值、AUC、两种准确率、四格计数、重载检查结果 |

## 7. 替换成自己的实验 CSV

1. **写清应用场景。** 如“新供者的样本在处理前，能否根据表达特征预测反应”。每行对应的实验单位、特征测量时刻、标签定义必须先确定。
2. **从原始实验记录分组。** 同一供者的所有样本分在同一侧。可先用 `GroupShuffleSplit` 留出测试供者，再在训练供者内划出验证供者；显式把验证表传给 `fit(..., tuning_data=val)`，而不是继续用本例的随机 `holdout_frac`。核对三个集合的供者交集为空且各有两类；跨板或跨中心应用需相应的留组验证。
3. **检查泄漏。** 删除事后才测得的指标、标签副本、供者或文件名等标识。需要学习参数的外部预处理（如填补、缩放、基因筛选）只在训练部分拟合，再应用于验证和测试。数万基因、几十位供者时，优先比较低维预定义特征及简单模型，不要把更多候选当作更多证据。
4. **改目标列、概率列与评估脚本。** 两处改名还不够：`01` 中的重编码、`02` 中的 `positive_class`、`03` 的 `[1]` 与混淆矩阵顺序要一致。无标签新样本只能输出预测，不能计算 AUC。若终点是荧光强度等连续变量，应改做回归并在原单位报告误差，不再计算混淆矩阵。

## 8. 常见问题

| 现象 | 优先检查 |
|---|---|
| 日志提示无法导入 torch，训练是否失败？ | 本次也出现了该提示；限定的两种 CPU 树模型均成功。看排行榜是否包含预期模型，不为消除提示盲目安装 GPU 组件。 |
| `run/model` 已存在，脚本退出 | 防止覆盖。把整个旧 `run/` 改名（如 `run_old/`），从 01 重跑。 |
| 找不到 `run/train.csv` | 在仓库根目录运行，先执行 01；示例的相对路径从当前目录解析。 |
| 高 AUC 却仍然漏判 | 对照混淆矩阵；排序、概率校准、决策阈值是三个问题。 |
| 换电脑加载失败 | 保留完整模型目录；先复原相同的 Python 和依赖版本。本教程只验证了同环境重载。 |
| 想知道哪个基因“导致”了预测结果 | 模型作预测，不识别因果。特征重要性可以提示模型依赖的输入，不能替代扰动实验或因果设计。 |

**进一步阅读：** [官方表格快速入门](https://auto.gluon.ai/stable/tutorials/tabular/tabular-quick-start.html)展示更多默认候选和评估接口；本例有意缩小模型集合，便于先学清数据划分和结果解释。[2]

## References

1. AutoGluon 1.6.1 documentation. [cited 2026 Dec 3]. Available from: https://auto.gluon.ai/stable/
2. AutoGluon Tabular - Quick Start - AutoGluon 1.6.1 documentation. [cited 2026 Dec 3]. Available from: https://auto.gluon.ai/stable/tutorials/tabular/tabular-quick-start.html
3. load_breast_cancer — scikit-learn 1.9.1 documentation. [cited 2026 Dec 3]. Available from: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
