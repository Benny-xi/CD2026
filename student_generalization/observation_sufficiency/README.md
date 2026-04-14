# 学生级观测充分度敏感性实验

本目录用于完成论文中的“实验 B：学生级观测充分度敏感性分析”。

## 实验目标

验证现有认知诊断模型（当前以 NeuralCD 为主）是否对学生在训练阶段的观测充分度敏感。

核心问题是：

- 在控制学生训练交互规模后，NeuralCD 对知识点观测覆盖程度不同的学生，其测试泛化性能是否存在系统性差异？

## 三个核心指标

对每个学生，仅基于 `train.csv` 统计：

1. `train_interaction_count`
   训练交互数，对应 observation depth。

2. `train_unique_concept_coverage`
   训练阶段涉及的不同知识点数量，对应 observation breadth。

3. `depth_per_concept`
   平均每个知识点被观察多少次：

   `depth_per_concept = train_interaction_count / train_unique_concept_coverage`

这个指标用于解释：高 coverage 不一定表示观测更充分；在总交互有限时，更高的 coverage 也可能意味着单个知识点上的有效证据更稀薄。

## 实验 B1：二维分组主实验

### 分组方式

仅对出现在 `test.csv` 中的学生做分组。

第一步：

- 按 `train_interaction_count` 的中位数，将测试学生划分为：
  - `LowDepth`
  - `HighDepth`

第二步：

- 在每个 depth 层内部，再按 `train_unique_concept_coverage` 做三分位分组：
  - `LowBreadth`
  - `MidBreadth`
  - `HighBreadth`

最终得到 6 个组：

- `LowDepth-LowBreadth`
- `LowDepth-MidBreadth`
- `LowDepth-HighBreadth`
- `HighDepth-LowBreadth`
- `HighDepth-MidBreadth`
- `HighDepth-HighBreadth`

### 评估指标

在 `test.csv` 上，对每个组分别计算：

- `AUC`
- `ACC`

同时输出：

- `student_count`
- `test_interaction_count`
- `avg_train_interaction_count`
- `avg_train_unique_concept_coverage`
- `avg_depth_per_concept`
- `warning`

如果某个组的学生数或测试交互数过少，会在 `warning` 字段中标出。

## 实验 B2：机制分析辅助实验

按 `depth_per_concept` 将测试学生分成三组：

- `LowDPC`
- `MidDPC`
- `HighDPC`

然后分别在测试集上计算：

- `AUC`
- `ACC`

并输出：

- `student_count`
- `test_interaction_count`
- `avg_train_interaction_count`
- `avg_train_unique_concept_coverage`
- `avg_depth_per_concept`
- `warning`

## 输入文件

默认输入：

- `train.csv`
- `valid.csv`
- `test.csv`
- NeuralCD 训练好的模型参数文件 `best_model.pt`

默认兼容现有字段：

- `stu_id`
- `exer_id`
- `cpt_seq`
- `label`

## 输出文件

### B1 主实验

- `b1_group_metrics.csv`
- `b1_summary.json`

### B2 机制分析

- `b2_group_metrics.csv`
- `b2_summary.json`

### 图像

- `b1_auc_heatmap.png`
- `b1_acc_heatmap.png`
- `b2_group_bar.png`

## 运行方式

```powershell
python student_generalization\observation_sufficiency\run_observation_sufficiency.py ^
  --data-dir data\assist-09\process_data ^
  --checkpoint outputs\assist-09\neuralcd_paper\best_model.pt ^
  --output-dir outputs\assist-09\observation_sufficiency
```

画图：

```powershell
python student_generalization\observation_sufficiency\plot_observation_sufficiency.py ^
  --input-dir outputs\assist-09\observation_sufficiency
```

## 结果解释建议

### B1

优先比较：

- `LowDepth` 与 `HighDepth` 两层之间整体性能差异
- 在相同 depth 层内，breadth 从低到高时性能是上升、下降还是不稳定

如果在 `LowDepth` 层中，breadth 提高反而使性能下降，通常说明：

- 当总交互有限时，把有限观察分散到更多知识点上，会削弱每个知识点上的有效证据

### B2

如果 `depth_per_concept` 越高，AUC/ACC 越高，则说明：

- 比起单纯看覆盖多少知识点，平均每个知识点被观察得是否足够充分，可能更能解释模型泛化表现

## 可复现性说明

本实验本身不包含随机划分。
分组完全由训练集统计量确定，因此过程是确定性的。
脚本中仍会固定随机种子，仅用于保持整体实验习惯一致。
