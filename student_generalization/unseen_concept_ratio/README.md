# 测试样本级未观测知识点比例实验

本目录用于验证：

- 当测试题涉及更多“训练阶段未观测知识点”时，NeuralCD 的性能是否下降。

## 实验目标

对每条测试样本 `(u, e)`，基于训练集统计学生 `u` 已见过的知识点集合，再计算该测试题中有多少知识点对学生来说是未观测的。

核心研究问题：

- 当测试预测需要模型对学生未观测知识点进行推断时，现有认知诊断模型性能是否下降？

## 指标定义

对每个学生 `u`，只基于 `train.csv` 统计：

- `C_u_train`
  学生在训练集见过的知识点集合

对每条测试样本 `(u, e)`，设题目知识点集合为 `Q_e`，定义：

- `unseen_concept_ratio = |Q_e \\ C_u_train| / |Q_e|`

它表示：该测试题知识点中，有多大比例是学生训练阶段未见过的。

## 分组方式

按 `unseen_concept_ratio` 将测试样本分为三组：

- `SeenOnly`
  `rho == 0`

- `PartiallyUnseen`
  `0 < rho < 1`

- `FullyUnseen`
  `rho == 1`

## 每组输出指标

- `AUC`
- `ACC`
- `sample_count`
- `student_count`
- `avg_question_concept_count`
- `avg_unseen_concept_ratio`
- `positive_label_ratio`

## 增强实验

为了减少多知识点题复杂度的干扰，再对“单知识点题子集”重复相同分析。

此时只保留：

- `|Q_e| == 1`

的测试样本，再重新进行同样的分组与评估。

## 输入输出

输入：

- `train.csv`
- `test.csv`
- NeuralCD 模型参数文件 `best_model.pt`

输出：

- `c1_group_metrics.csv`
- `c1_summary.json`
- `test_samples_with_unseen_ratio.csv`
- `c1_auc_acc_bar.png`
- `c1_sample_count_bar.png`

增强实验输出：

- `c1_single_concept_group_metrics.csv`
- `c1_single_concept_summary.json`
- `single_concept_test_samples_with_unseen_ratio.csv`
- `c1_single_concept_auc_acc_bar.png`
- `c1_single_concept_sample_count_bar.png`

## 运行方式

```powershell
python student_generalization\unseen_concept_ratio\run_unseen_concept_ratio.py ^
  --data-dir data\assist-09\process_data ^
  --checkpoint outputs\assist-09\neuralcd_paper\best_model.pt ^
  --output-dir outputs\assist-09\unseen_concept_ratio
```

画图：

```powershell
python student_generalization\unseen_concept_ratio\plot_unseen_concept_ratio.py ^
  --input-dir outputs\assist-09\unseen_concept_ratio
```

## 规范说明

- 分组依据严格只来自 `train.csv`
- 性能评估严格只在 `test.csv` 上完成
- 不使用验证集或测试集定义学生的已观测知识点集合
- 整个分组过程不涉及随机划分，因此实验是确定性的
