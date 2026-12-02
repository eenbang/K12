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

```sh
make eval
# 或者在其他路径读取同一数据包
python -m src.evaluate --data "数据包路径"
```

没有 make 时，安装使用 `python -m pip install -r requirements.txt`，训练评测使用 `python -m src.evaluate`，测试按 Makefile 中的三条命令运行。评测会重新生成权重、reports/metrics.json 和本地逐题错误文件 reports/errors.json。

## 模型与结果

[src/model.py](src/model.py) 按学科训练，将规范化的题干、选项和年级转换成稀疏特征。每个标签的逻辑回归独立打分。比较字符基线、加入词特征、使用平衡类别权重三种方法，每种尝试 0.15、0.30、0.50 三个阈值。每科先比较 Micro-F1，平局再比较 Macro-F1。达到阈值的标签按分数降序最多取四项，全部低于阈值时取分数最高的一项。只使用正式推理接口的四个字段。

| 验证范围 | Micro-F1 | Macro-F1 |
|---|---:|---:|
| 总体（142 类） | 0.6383 | 0.5326 |
| 数学 | 0.2548 | 0.2494 |
| 英语 | 0.9031 | 0.8739 |
| 物理 | 0.9914 | 0.9864 |
| 化学 | 0.9776 | 0.9849 |

135 个固定尾部类的 Macro-F1 为 **0.5333**。分科选择提高了各科的 Micro-F1，但数学题推荐的标签数也增加了。总体 Micro-F1 按所有标签判定合并计数，低于统一字符基线的 0.6714。对照细节见 [消融记录](reports/ablation.md)、[评测数据](reports/metrics.json) 和 [实验报告](reports/final_report.pdf)。

## 目录与来源

- `predict.py` 提供验收接口；`src/` 包含推理、评测、界面和压缩权重；`baseline/model.py` 定义对照模型。
- `tests/` 覆盖字段处理、预测约束、固定类别评分和完整的小数据训练流程。`make test` 同时运行 Ruff 和覆盖率检查。
- 本地旧演示保存在 `中期版本/`。Git 按提交清单放行源码、模型、复现说明、测试和报告。
- 数学数据来自 [TAL Education Group / TAL-SCQ5K](https://github.com/math-eval/TAL-SCQ5K)，原数据为 MIT 许可。其他三科来自 [Lu 等 / ScienceQA](https://github.com/lupantech/ScienceQA)，数据为 CC BY-NC-SA 4.0。课程包中的再编排和再分发条件以随包的《数据来源与许可》为准。
- 实现使用 scikit-learn（BSD-3-Clause）的 TF-IDF 与逻辑回归，无外部预训练模型。生成式 AI 辅助编写与重构代码、测试和文档，报告指标来自本地实际运行。
