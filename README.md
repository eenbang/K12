# 四学科题目知识点标注

输入题干、选项、学科和年级，离线返回本学科最多四个知识点 ID。仓库自带训练好的模型，演示和推理均可脱离原始数据包运行。

## 环境和运行

在仓库根目录使用 Python 3.12.16。本机已在 Anaconda 的 `pythonclass` 环境验证。

```sh
conda activate pythonclass
make setup
python -m src.app
make test
```

离线调用示例：

```python
from predict import predict

labels = predict({
    "subject": "英语", "grade": "2年级",
    "question": "Which greeting is correct for a letter?",
    "options": ["A. Dear grandma megan,", "B. Dear Grandma Megan,"],
})
print(labels)
```

第一次调用读取 `src/weights.joblib`，同一进程复用模型。图形界面可查看标签 ID 和名称。空题干或未知学科返回空列表，缺省年级按“未知”处理。

## 从课程数据复现

将教师提供的 `知识点标注数据集_学生用/` 放在仓库根目录，其中须包含 train.jsonl、validation.jsonl、label_taxonomy.json 和 tail_labels.json。保持教师原始划分。训练 3,312 题，验证 1,114 题；1,112 道教师测试题独立保管。原始题库不随 Git 仓库提交。

重新训练另需一个含 CPU PyTorch 和 Transformers 的 Python 环境。实际训练使用 Python 3.14、PyTorch 2.14.1 CPU 和 Transformers 5.20.2。可将 `K12_TORCH_PYTHON` 指向该环境的 Python，以便主程序调用。

准备本地 [BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5)（MIT，版本 `7999e1d3359715c523056ef9478215996d62a620`）完整快照，设 `K12_BGE_DIR` 指向快照目录，或放入对应的默认 Hugging Face 缓存路径。离线推理直接使用随仓库提供的权重和 NumPy，无需 PyTorch、Transformers 或模型缓存。

```sh
make eval
# 或者在其他路径读取同一数据包
python -m src.evaluate --data "数据包路径"
```

没有 make 时，安装使用 `python -m pip install -r requirements.txt`，训练评测使用 `python -m src.evaluate`，测试按 Makefile 中的三条命令运行。评测会重新生成权重、reports/metrics.json 和本地逐题错误文件 reports/errors.json。

## 模型与结果

数学先用题干、选项和公式特征训练层级核分类器，再与轻量卷积模型按 75% 和 25% 加权。分类器同时学习标签及其上层类别。年级先验依据训练集估计，按验证表现决定是否启用。数学前两名分数相差小于 0.06 时，用微调后的 BGE-small-zh-v1.5 复判，两路得分等权融合，阈值改为 0.35。

按学科比较六种候选、是否启用年级先验和五档阈值，使用 Micro-F1 + 1.4 × Macro-F1 − 0.07 × 标签数平均绝对误差选型。英语和化学选用了同年级题目权重更大的层级核分类器。

| 指标 | 上一版 | 当前版 | 优秀线 |
|---|---:|---:|---:|
| Micro-F1 | 0.6918 | 0.7049 | ≥ 0.86 |
| Macro-F1 | 0.5589 | 0.6077 | ≥ 0.78 |
| 尾部 Macro-F1 | 0.5615 | 0.6126 | ≥ 0.65 |
| 最低单类 F1 | 0.0000 | 0.0000 | ≥ 0.40 |
| 标签数平均绝对误差 | 0.0691 | 0.1320 | ≤ 0.30 |
| CPU 平均时延 | 15.65 ms | 9.75 ms | 20 ms |

| 学科 | Micro-F1 | Macro-F1 |
|---|---:|---:|
| 化学 | 1.0000 | 1.0000 |
| 数学 | 0.3056 | 0.3382 |
| 物理 | 1.0000 | 1.0000 |
| 英语 | 0.9343 | 0.9500 |

单线程 CPU 预热 20 题后，均值 9.75 ms，中位数 7.82 ms，P95 38.00 ms。模型加载 820 ms，权重 61.2 MiB。

固定验证集仍有 31 个标签的 F1 为 0。正式分数以教师隐藏测试集为准。

## 目录与来源

- `predict.py` 提供验收接口；`src/` 包含推理、评测、界面和压缩权重；`baseline/model.py` 定义对照模型。
- `tests/` 覆盖字段处理、预测约束、固定类别评分和完整的小数据训练流程。`make test` 同时运行 Ruff 和覆盖率检查。
- 本地旧演示保存在 `中期版本/`。Git 按提交清单放行源码、模型、复现说明、测试和报告。
- 数学数据来自 [TAL Education Group / TAL-SCQ5K](https://github.com/math-eval/TAL-SCQ5K)，原数据为 MIT 许可。其他三科来自 [Lu 等 / ScienceQA](https://github.com/lupantech/ScienceQA)，数据为 CC BY-NC-SA 4.0。课程包中的再编排和再分发条件以随包的《数据来源与许可》为准。
- 实现使用 scikit-learn（BSD-3-Clause）的 TF-IDF 与逻辑回归，数学分支另使用上述 MIT 许可的 BGE 权重。生成式 AI 辅助编写与重构代码、测试和文档，报告指标来自本地实际运行。
