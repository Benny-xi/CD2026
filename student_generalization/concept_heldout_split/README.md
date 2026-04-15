# 学生级知识点留出划分协议

本目录用于构造一种新的数据划分协议，用来研究：

- student-level unseen concept inference

它关注的是“同一学生未观测知识点”的推断问题，而不是全局新知识点冷启动。

## 协议目标

对于每个学生 `u`，单独划分其知识点集合，使得：

- 该学生验证集和测试集中的知识点尽量不出现在该学生的训练知识点集合中
- 这些知识点仍然可以出现在其他学生的训练集中

因此，本协议：

- 不是 global concept-disjoint split
- 不是全局 unseen concept cold-start
- 而是 per-student concept-heldout split

## 学生筛选条件

默认只让满足以下条件的学生参与 heldout 协议：

- `min_interactions_per_student = 15`
- `min_unique_concepts_per_student = 5`

不满足条件的学生不会参与知识点留出划分，其交互默认保留在训练集。

## 学生级知识点划分

对每个参与协议的学生 `u`：

1. 收集其全部交互涉及的知识点集合 `C_u`
2. 将 `C_u` 划分为三部分：
   - `C_u_train`
   - `C_u_val`
   - `C_u_test`

目标比例近似为：

- `7 : 1 : 2`

这里优先保证的是知识点集合比例，而不是交互数的严格比例。

## 样本分配规则

对每条交互 `(u, e)`，设题目知识点集合为 `Q_e`：

- 若 `Q_e ⊆ C_u_train`，则分到 `train`
- 若 `Q_e ⊆ C_u_val`，则分到 `val`
- 若 `Q_e ⊆ C_u_test`，则分到 `test`
- 若 `Q_e` 同时跨越多个子集合，则标记为 `mixed`

## 两种模式

### `strict` 模式

- 只保留完全落在单一知识点子集中的样本
- 所有 `mixed` 样本直接丢弃
- 这是后续主实验使用的协议

### `analysis` 模式

- 最终仍然输出 `train / val / test`
- 但会在 `interaction_assignment.csv` 中完整保留每条样本的分配原因与可见性标签
- 样本会被额外标记为：
  - `SeenOnly`
  - `PartiallyUnseen`
  - `FullyUnseen`

当前默认先构造 `strict` 版本，同时保留完整的样本级标注信息，便于后续分析。

## 当前默认输出路径

当前脚本默认将结果写到：

- `data/assist-09/concept_heldout_process_data`

这与原始标准数据目录：

- `data/assist-09/process_data`

保持并行，便于直接接入现有训练流程。

## 输出文件与格式

### 标准训练输入文件

下面这三个文件的格式与 `data/assist-09/process_data` 完全一致：

- `train.csv`
- `valid.csv`
- `test.csv`

字段统一为：

- `stu_id`
- `exer_id`
- `cpt_seq`
- `label`

其中：

- `cpt_seq` 使用与原 `process_data` 一致的字符串格式，例如 `1,24,44`
- 不使用带方括号的列表字符串

### 兼容保留文件

为了兼容早期分析脚本，脚本仍会额外生成：

- `train_concept_heldout.csv`
- `val_concept_heldout.csv`
- `test_concept_heldout.csv`

它们与 `train.csv / valid.csv / test.csv` 内容一致，只是文件名不同。

### 中间标注文件

- `student_concept_partition.csv`
  - 每个学生的知识点划分结果
- `interaction_assignment.csv`
  - 每条样本被分配到 `train / val / test / mixed` 的原因
- `student_summary.csv`
  - 每个学生的交互数、知识点数与是否参与协议

### 汇总文件

- `split_summary.json`
- `heldout_analysis.json`

### 图像文件

- `split_interaction_count_bar.png`
- `test_seen_status_bar.png`
- `heldout_concept_count_distribution.png`

## 运行方式

构造协议数据：

```powershell
python student_generalization\concept_heldout_split\build_concept_heldout_split.py ^
  --data-dir data\assist-09\process_data ^
  --output-dir data\assist-09\concept_heldout_process_data ^
  --mode strict
```

统计分析：

```powershell
python student_generalization\concept_heldout_split\analyze_concept_heldout_split.py ^
  --input-dir data\assist-09\concept_heldout_process_data
```

绘图：

```powershell
python student_generalization\concept_heldout_split\plot_concept_heldout_split.py ^
  --input-dir data\assist-09\concept_heldout_process_data
```

## 结果解释建议

这个协议保证的是：

- 对每个学生 individually，其训练知识点与验证/测试知识点尽量不重叠

它不保证：

- 全局知识点不重叠

因此，如果该协议能够稳定构造出足够多的 `FullyUnseen` 测试样本，并且 `mixed` 样本比例可控，那么它非常适合作为后续“学生级未观测知识点推断”主实验的数据基础。
