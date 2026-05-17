# 基于 MIMIC-IV 的 ICU 脓毒症 24 小时早期预警模型研究

## 摘要

本文基于 MIMIC-IV 重症监护数据库，构建了一个“利用预测时刻前 6 小时生命体征和 GCS、前 24 小时实验室指标、尿量、通气状态及共病信息，预测未来 24 小时内是否发生脓毒症”的二分类模型。

在数据构建阶段，本文以成年患者首次 ICU stay 为研究对象，依据 Sepsis-3 规则定义阳性样本，并采用 1:1 匹配的方式构造平衡数据集。最终得到 `4320` 条样本，其中阳性样本 `2160` 条，阴性样本 `2160` 条。VS Code

在建模阶段，采用 Logistic Regression、Random Forest 与 XGBoost 三类模型进行对比，并在外层 `8:2` 训练测试划分的基础上，在训练集内部对 XGBoost 实施 `5-fold CV + RandomizedSearchCV` 调参。实验结果表明，调参后的 XGBoost 在测试集上取得 `ROC-AUC=0.8465`、`PR-AUC=0.8488`、`Accuracy=0.7639`、`Precision=0.7627`、`Recall=0.7662`、`F1=0.7644`，总体表现优于其余基线模型。

结果表明，意识状态、呼吸支持强度、实验室检查缺失模式、肾功能相关指标及呼吸频率等变量对脓毒症早期预警具有较高贡献。本文建立的方法具备较好的区分能力，可为 ICU 场景下的脓毒症早期识别提供定量参考。

**关键词：** 脓毒症；MIMIC-IV；早期预警；XGBoost；交叉验证；二分类模型

本文研究的目标为：

1. 基于 ICU 患者已有监测信息，建立脓毒症早期预警模型。
2. 在预测时刻给出患者未来 24 小时内是否会发生脓毒症的判断。
3. 比较不同机器学习模型的性能，并给出最优方案。



## 1. 数据来源与数据集构建

### 1.1 数据来源

看 数据提取介绍.md

### 1.2 样本定义

本文以成年患者首次 ICU stay 为研究对象，并定义如下：

1. **阳性样本：** 患者在 ICU stay 内最终发生脓毒症，且满足可以提前 24 小时进行预测。  
   设脓毒症发生时刻为 $t_o$，则预测时刻为：

$$
t_p=t_o-24h
$$

2. **阴性样本：** ICU stay 内未发生脓毒症的患者。为与阳性样本保持时间分布可比性，为每个阴性样本随机分配合理的预测时刻。

3. **观察窗口：** 对于任一样本，只能使用预测时刻之前的数据。观察窗口定义为：

$$
[t_p-6h,\ t_p]
$$

### 1.3 数据规模

经过筛选与匹配，最终得到：

- 总样本数：`4320`
- 阳性样本：`2160`
- 阴性样本：`2160`

在最终建模阶段，采用外层 `8:2` 划分：

- 训练集：`3456`

- 测试集：`864`

  

## 2. 特征选取

最终输入模型的特征共 `44` 个（编码前），包括：

**1. 静态特征**

- `gender`
- `anchor_age`
- `admission_type`
- `first_careunit`
- `charlson_comorbidity_index`
- `charlson_missing`

**2. 预测时刻前 6 小时生命体征**

- `heart_rate_latest_6h`
- `sbp_latest_6h`
- `mbp_latest_6h`
- `resp_rate_latest_6h`
- `temperature_latest_6h`
- `spo2_latest_6h`
- 对应缺失标记列

**3. 预测时刻前 6 小时 GCS**

- `gcs_latest_6h`
- `gcs_unable_flag_6h`
- `gcs_missing_6h`

**4. 预测时刻前 24 小时实验室指标**

- `aniongap_latest_24h`
- `bicarbonate_latest_24h`
- `wbc_latest_24h`
- `platelet_latest_24h`
- `creatinine_latest_24h`
- `glucose_latest_24h`
- `bun_latest_24h`
- `sodium_latest_24h`
- `potassium_latest_24h`
- 对应缺失标记列

**5. 尿量特征**

- `urine_output_6h`
- `urine_output_24h`
- `urine_missing_6h`
- `urine_missing_24h`

**6. 通气特征**

- `invasive_vent_flag_6h`

### 2.3 特征预处理方法

对不同类型变量采用如下处理策略：

1. **数值变量：**
   - 缺失值采用中位数填补；
   - 对 Logistic Regression 进行标准化；
   - 对树模型不做标准化。

2. **类别变量：**
   
   - 缺失值采用众数填补；
   
   - 采用 One-Hot 编码。
   
     

## 3. 模型选取

### 3.1 基线模型

为确保结果具有可比性，本文先建立两个基线模型：

1. Logistic Regression
2. Random Forest

其作用在于提供线性模型和传统集成树模型的参考结果。

### 3.2 XGBoost 模型

考虑到本问题的特征为结构化临床数据，且变量之间存在非线性关系，本文采用 XGBoost 作为主模型。其目标函数可写为：

$$
\mathcal{L}=\sum_{i=1}^{n} l(y_i,\hat{y}_i)+\sum_{k=1}^{K}\Omega(f_k)
$$

其中：

- $l(y_i,\hat{y}_i)$ 表示样本损失函数；
- $f_k$ 表示第 $k$ 棵决策树；
- $\Omega(f_k)$ 表示模型复杂度正则项。

XGBoost 通过迭代累加树模型，能够较好地处理非线性、变量交互以及缺失模式。



## 4. 训练过程

### 4.1 外层测试集

先将全部样本按 `8:2` 划分为训练集和测试集。测试集仅用于最终一次性能评估，不参与参数搜索。

### 4.2 内层交叉验证

在训练集内部，对 XGBoost 采用：

- `5-fold Stratified CV`
- `RandomizedSearchCV`

调参目标为：

- `refit_metric = ROC-AUC`

同时记录：

- `PR-AUC`
- `Accuracy`

### 4.3 最优超参数

训练集内部 `5-fold CV` 得到的最优参数为：

| 参数               | 最优值 |
| ------------------ | ------ |
| `n_estimators`     | `200`  |
| `max_depth`        | `4`    |
| `learning_rate`    | `0.05` |
| `subsample`        | `0.8`  |
| `colsample_bytree` | `0.6`  |
| `min_child_weight` | `3`    |
| `gamma`            | `0.0`  |
| `reg_lambda`       | `3`    |

对应的交叉验证结果为（在训练集中取得的）：

- `CV ROC-AUC = 0.8259`
- `CV PR-AUC = 0.8288`
- `CV Accuracy = 0.7436`




## 5. 实验结果与分析

### 5.1 不同模型对比

| 模型                       |    ROC-AUC |     PR-AUC |   Accuracy |  Precision |     Recall |         F1 |
| -------------------------- | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: |
| Logistic Regression        |     0.8110 |     0.8112 |     0.7442 |     0.7459 |     0.7407 |     0.7433 |
| Random Forest              |     0.8351 |     0.8386 |     0.7523 |     0.7659 |     0.7269 |     0.7458 |
| XGBoost（5-fold CV tuned） | **0.8465** | **0.8488** | **0.7639** | **0.7627** | **0.7662** | **0.7644** |

由表可见，调参后的 XGBoost 在各主要指标上整体优于两类基线模型，说明其更适合本研究中的结构化 ICU 临床特征。



### 5.2 最优模型混淆矩阵

调参后 XGBoost 在测试集上的混淆矩阵为：

- `TN = 329`
- `FP = 103`
- `FN = 101`
- `TP = 331`

说明：

1. 模型能够正确识别大部分未来 24 小时内会发生脓毒症的样本；
2. 精确率与召回率较为接近，模型没有明显偏向过度报警或过度保守；
3. 在固定阈值 `0.5` 的条件下，模型整体取得了较好的平衡效果。

![图3 最优模型混淆矩阵](model_output/paper_figures/figure_3_confusion_matrix.png)

_图3 调参后 XGBoost 在测试集上的混淆矩阵。_

![图4 最优模型 ROC 与 PR 曲线](model_output/paper_figures/figure_4_roc_pr_curves.png)

_图4 调参后 XGBoost 的 ROC 曲线与 PR 曲线，反映模型整体排序能力与对阳性样本的综合识别能力。_

### 10.3 重要特征分析

从特征重要性结果看，排名靠前的变量包括：

1. `gcs_unable_flag_6h`
2. `invasive_vent_flag_6h`
3. `gcs_latest_6h`
4. `sodium_missing_24h`
5. `glucose_missing_24h`
6. `bicarbonate_missing_24h`
7. `creatinine_missing_24h`
8. `resp_rate_latest_6h`
9. `bun_latest_24h`
10. `urine_output_24h`

这说明模型重点利用了以下几类信息：

**1. 意识状态**

`gcs_unable_flag_6h` 与 `gcs_latest_6h` 权重较高，说明意识障碍与脓毒症风险密切相关。

**2. 呼吸支持强度**

`invasive_vent_flag_6h` 权重较高，说明需要有创机械通气的患者在短期内发展为脓毒症的风险更高。

**3. 检查缺失模式**

`sodium_missing_24h`、`glucose_missing_24h`、`creatinine_missing_24h` 等变量较重要，说明“是否被抽血检查”本身也是病情严重程度和临床关注程度的反映。

**4. 肾功能与代谢状态**

`bun_latest_24h`、`creatinine_missing_24h` 等变量提示肾功能负担与脓毒症发生存在较强相关性。

**5. 呼吸与循环状态**

`resp_rate_latest_6h`、`urine_output_24h` 等变量反映了患者在脓毒症发生前的呼吸代偿和液体管理状态。

![图5 最优模型特征重要性 Top 15](problem1_model_output/paper_figures/figure_5_feature_importance_top15.png)

_图5 调参后 XGBoost 的前 15 个重要特征。_

![图6 关键连续特征分布](problem1_model_output/paper_figures/figure_6_key_continuous_features.png)

_图6 两类样本在 GCS、呼吸频率、BUN 和 24 小时尿量等关键连续特征上的分布差异。_

![图7 关键二元与缺失特征比例](problem1_model_output/paper_figures/figure_7_binary_feature_rates.png)

_图7 两类样本在有创通气、GCS 无法评分标记及部分实验室缺失标记上的比例差异。_

## 11. 模型优点与不足


### 11.2 模型不足

1. **样本量仍偏小**  
   当前任务定义为“首次 ICU stay + 提前 24 小时预测 + 1:1 平衡采样”，使可用样本数受到限制。

2. **类别分布并非真实临床患病率**  
   数据集采用平衡采样，适合建模比较，但不能直接代表真实 ICU 场景下的患病概率。


## 12. 结论

本文基于 MIMIC-IV 数据库，建立了一个针对 ICU 患者的脓毒症 24 小时早期预警模型。通过构建时间约束明确的特征窗口，并采用外层 `8:2` 划分与训练集内部 `5-fold CV + RandomizedSearchCV` 的调参策略，最终得到以 XGBoost 为核心的最优模型。

实验结果表明，该模型在测试集上取得：

- `ROC-AUC = 0.8465`
- `PR-AUC = 0.8488`
- `Accuracy = 0.7639`
- `Precision = 0.7627`
- `Recall = 0.7662`
- `F1 = 0.7644`



## 13. 附录：文件说明

本文对应的主要实验文件如下：

- 数据集说明：[problem1_README.md](/home/jack/桌面/libang_medical/algo/problem1_README.md)
- 精简训练表：[24h_early_warning_dataset_compact.csv](/home/jack/桌面/libang_medical/algo/problem1_output/datasets/24h_early_warning_dataset_compact.csv)
- 训练脚本：[train_problem1_models.py](/home/jack/桌面/libang_medical/algo/train_problem1_models.py)
- 训练结果：[training_summary.json](/home/jack/桌面/libang_medical/algo/problem1_model_output/training_summary.json)
- 调参结果：[xgboost_cv_results.csv](/home/jack/桌面/libang_medical/algo/problem1_model_output/xgboost_cv_results.csv)
- 最优参数：[xgboost_best_params.json](/home/jack/桌面/libang_medical/algo/problem1_model_output/xgboost_best_params.json)
