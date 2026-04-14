# 学生泛化能力实验

本文件夹专门用于评估 NeuralCD 在“训练阶段观测充分程度不同的学生”上的泛化能力。

## 实验目标

我们根据学生在训练集中的知识点覆盖情况，将测试集中的学生划分为多个组别，再分别评估每个组的模型表现。

这个实验主要回答以下问题：

- NeuralCD 是否对训练阶段知识点覆盖更充分的学生泛化得更好？
- 对于训练阶段知识点覆盖不足的学生，模型性能是否会明显下降？

## 观测充分性的定义

对 `train.csv` 中的每个学生，计算：

- `train_unique_concept_coverage`

它表示该学生在训练集中所有作答记录中出现过的不同知识点数量。

这里严格只使用训练集来定义这个量，不使用验证集和测试集信息，因此不会产生信息泄漏。

## 分组方式

默认分组方式为：

- 按测试集学生的训练知识点覆盖数做四分位分组

最终得到四个组：

- `Q1`
- `Q2`
- `Q3`
- `Q4`

其中：

- `Q1` 表示训练知识点覆盖最低的学生组
- `Q4` 表示训练知识点覆盖最高的学生组

## 评估内容

对测试集中的每个组，分别计算：

- 学生数量
- 测试交互数量
- 平均训练知识点覆盖数
- AUC
- ACC

## 文件说明

- `group_eval.py`：按学生组别评估模型表现的主脚本
- `README.md`：实验说明文档

## 运行示例

```powershell
python student_generalization\group_eval.py ^
  --data-dir data\assist-09\process_data ^
  --checkpoint outputs\assist-09\neuralcd_paper\best_model.pt ^
  --output-dir outputs\assist-09\student_generalization
```
