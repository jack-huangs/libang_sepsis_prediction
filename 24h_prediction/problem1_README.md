# 问题 1：脓毒症早期预警数据集

这个目录下的第一版脚本解决的是：

- 用 **预测时刻前 6 小时** 的生命体征
- 用 **预测时刻前 6 小时** 的 GCS
- 用 **预测时刻前 24 小时** 的实验室、尿量、共病
- 用 **预测时刻前 6 小时** 的通气状态
- 预测 **未来 24 小时内** 是否会发生脓毒症

脚本：

- [build_problem1_24h_full_dataset.py](/home/jack/桌面/libang_medical/algo/build_problem1_24h_full_dataset.py)
- [build_problem1_24h_compact_dataset.py](/home/jack/桌面/libang_medical/algo/build_problem1_24h_compact_dataset.py)

输出目录：

- [problem1_output](/home/jack/桌面/libang_medical/algo/problem1_output)

## 这版数据集怎么定义

### 一条样本是什么意思

一条样本不是“一个病人”，而是：

- 一个 ICU stay
- 一个预测时刻 `prediction_time`
- 用 `prediction_time` 前 6 小时的数据
- 预测接下来 24 小时内是否发生 sepsis

### 正样本

- 这个 ICU stay 后来真的发生了 sepsis
- `prediction_time = onset_time - 24h`

### 负样本

- 这个 ICU stay 没有 sepsis
- 为了和正样本时间分布更像，会给它随机分配一个合理的预测时刻

## 当前实际纳入的特征

当前真正用于训练的是 `compact` 版数据集。它是从 `full` 版里再筛出来的一版更克制的特征集。

这版可以按 6 组理解：

### 1. 静态基础特征

- `gender`
- `anchor_age`
- `admission_type`
- `first_careunit`
- `charlson_comorbidity_index`
- `charlson_missing`

### 2. 前 6 小时生命体征特征

变量包括：

- 心率 `heart_rate`
- 收缩压 `sbp`
- 舒张压 `dbp`
- 平均动脉压 `mbp`
- 呼吸频率 `resp_rate`
- 体温 `temperature`
- 血氧饱和度 `spo2`

当前只保留：

- `latest`
- `missing flag`

### 3. 前 6 小时 GCS 特征

保留：

- `latest`
- `gcs_unable_flag_6h`
- `missing flag`

### 4. 前 24 小时实验室特征

- 阴离子间隙 `aniongap`
- 碳酸氢根 `bicarbonate`
- 白细胞 `wbc`
- 血小板 `platelet`
- 肌酐 `creatinine`
- 葡萄糖 `glucose`
- 尿素氮 `bun`
- 钠 `sodium`
- 钾 `potassium`

当前每个变量只保留：

- `latest`
- `missing flag`

说明：

- `albumin / bilirubin_total / lactate / ph` 因缺失较多，已从 `compact` 版中删除

### 5. 尿量特征

- `urine_output_6h`
- `urine_output_24h`
- `urine_missing_6h`
- `urine_missing_24h`

### 6. 通气特征

- `invasive_vent_flag_6h`

## 这版脚本用了哪些数据

原始 MIMIC-IV：

- [icustays.csv.gz](/home/jack/桌面/libang_medical/mimic-iv-3.1/icu/icustays.csv.gz)
- [patients.csv.gz](/home/jack/桌面/libang_medical/mimic-iv-3.1/hosp/patients.csv.gz)
- [admissions.csv.gz](/home/jack/桌面/libang_medical/mimic-iv-3.1/hosp/admissions.csv.gz)
- [chartevents.csv.gz](/home/jack/桌面/libang_medical/mimic-iv-3.1/icu/chartevents.csv.gz)
- [labevents.csv.gz](/home/jack/桌面/libang_medical/mimic-iv-3.1/hosp/labevents.csv.gz)
- [outputevents.csv.gz](/home/jack/桌面/libang_medical/mimic-iv-3.1/icu/outputevents.csv.gz)
- [diagnoses_icd.csv.gz](/home/jack/桌面/libang_medical/mimic-iv-3.1/hosp/diagnoses_icd.csv.gz)

Sepsis onset 辅助来源：

- [sepsis3_patients.csv](/home/jack/桌面/libang_medical/sepsisData-mimic-iv/output/sepsis3_patients.csv)

说明：

- 这里把 `onset_time` 定义成 `max(suspected_infection_time, sofa_time)`
- 也就是感染怀疑和 SOFA 条件都满足时，较晚的那个时刻

## 表之间怎么连接

不是只靠一个“病人 ID”。

MIMIC-IV 里常用 3 个主键：

- `subject_id`：病人 ID
- `hadm_id`：一次住院 ID
- `stay_id`：一次 ICU stay ID

这版脚本主要用了下面这些连接：

1. `icustays` 连 `patients`

- 连接键：`subject_id`
- 作用：给 ICU stay 补上性别、年龄

2. `icustays` 连 `admissions`

- 连接键：`hadm_id`
- 作用：给 ICU stay 补上入院类型、种族、住院时间

3. `sepsis3_patients.csv` 连 ICU 母队列

- 连接键：`subject_id + stay_id`
- 作用：把 sepsis onset 信息对到对应 ICU stay 上

4. `chartevents` 连标签表

- 连接键：`stay_id`
- 再加时间条件：
  - `charttime > observation_start`
  - `charttime <= prediction_time`
- 作用：只取“预测时刻前 6 小时”的生命体征

4b. `chartevents` 也用于提取 GCS

- 连接键：`stay_id`
- 再加时间条件：
  - `charttime > observation_start`
  - `charttime <= prediction_time`
- 作用：只取“预测时刻前 6 小时”的 GCS 相关记录

5. `labevents` 连标签表

- 连接键：`hadm_id`
- 再加时间条件：
  - `charttime > prediction_time - 24h`
  - `charttime <= prediction_time`
- 作用：只取“预测时刻前 24 小时”的实验室

6. `outputevents` 连标签表

- 连接键：`stay_id`
- 再加时间条件：
  - `charttime > prediction_time - 24h`
  - `charttime <= prediction_time`
- 作用：统计预测时刻前的尿量

7. `diagnoses_icd` 连标签表

- 连接键：`hadm_id`
- 作用：计算 `charlson_comorbidity_index`

## 第一版输出文件

当前输出目录做了重新整理：

- `datasets/`：只放训练用 dataset 表
- `intermediate/labels/`：标签表
- `intermediate/features/`：各类中间特征表
- `intermediate/legacy/`：旧的中间表备份
- `metadata/`：各类 summary 文件

### 1. 标签表

- `intermediate/labels/24h_label_table.csv`

核心字段：

- `subject_id`
- `stay_id`
- `onset_time`
- `prediction_time`
- `observation_start`
- `label`

### 2. 生命体征特征表

- `intermediate/features/24h_vitals_features.csv`

包括：

- 心率
- 收缩压
- 舒张压
- 平均动脉压
- 呼吸频率
- 体温
- SpO2

每个变量做 6 小时统计：

- `mean`
- `min`
- `max`
- `std`
- `count`

### 2b. GCS 特征表

- `intermediate/features/24h_gcs_features.csv`

包括：

- GCS 总分
- GCS 相关记录数
- 是否存在 `No Response-ETT` 这类无法正常 verbal 评分的情况

### 3. 最终训练表

- `datasets/24h_early_warning_dataset_full.csv`

这个文件就是后面训练问题 1 的第一版训练集。

### 4. 精简特征版训练表

- `datasets/24h_early_warning_dataset_compact.csv`

这个文件是从 `full` 版里再筛出“更核心、更容易解释”的特征后得到的版本。

精简原则是：

- 保留静态基础信息
- 生命体征保留 `latest / min / max / missing`
- GCS 保留 `latest / min / max / unable / missing`
- 实验室保留 `latest / min / max / missing`
- 尿量保留 `6h/24h` 总量和缺失
- 通气保留几个核心 `flag`
- 共病保留 `charlson_comorbidity_index`

## 最终训练表每列代表什么

文件：

- `datasets/24h_early_warning_dataset_full.csv`

### 一、标识和静态信息

| 列名 | 含义 |
|------|------|
| `subject_id` | 病人 ID |
| `hadm_id` | 这次住院 ID |
| `stay_id` | 这次 ICU stay ID |
| `gender` | 性别 |
| `anchor_age` | 年龄 |
| `admission_type` | 入院类型 |
| `race` | 原始种族字段 |
| `race_group` | 合并后的种族类别 |
| `first_careunit` | 首个 ICU/病区单元 |

### 二、时间相关列

| 列名 | 含义 |
|------|------|
| `admittime` | 住院入院时间 |
| `dischtime` | 住院出院时间 |
| `icu_intime` | ICU 入科时间 |
| `icu_outtime` | ICU 出科时间 |
| `icu_los_hours` | ICU 总停留时长，单位小时 |
| `onset_time` | 脓毒症真正发生时间；负样本为空 |
| `prediction_time` | 用来做预测的时刻 |
| `observation_start` | 观察窗口开始时间；等于 `prediction_time - 6h` |
| `prediction_offset_hours` | `prediction_time` 距 ICU 入科过了多少小时 |

### 三、标签列

| 列名 | 含义 |
|------|------|
| `label` | 训练标签；`1` 表示未来 24 小时内会发生 sepsis，`0` 表示不会 |

### 四、6 小时生命体征窗口总体信息

| 列名 | 含义 |
|------|------|
| `vitals_chart_rows_6h` | 在前 6 小时窗口里匹配到多少个生命体征记录时点 |

### 五、心率特征

| 列名 | 含义 |
|------|------|
| `heart_rate_mean_6h` | 前 6 小时平均心率 |
| `heart_rate_min_6h` | 前 6 小时最低心率 |
| `heart_rate_max_6h` | 前 6 小时最高心率 |
| `heart_rate_std_6h` | 前 6 小时心率标准差 |
| `heart_rate_count_6h` | 前 6 小时心率记录数 |
| `heart_rate_missing_6h` | 前 6 小时是否完全没有心率记录；`1`=缺失 |

### 六、收缩压特征

| 列名 | 含义 |
|------|------|
| `sbp_mean_6h` | 前 6 小时平均收缩压 |
| `sbp_min_6h` | 前 6 小时最低收缩压 |
| `sbp_max_6h` | 前 6 小时最高收缩压 |
| `sbp_std_6h` | 前 6 小时收缩压标准差 |
| `sbp_count_6h` | 前 6 小时收缩压记录数 |
| `sbp_missing_6h` | 前 6 小时是否完全没有收缩压记录；`1`=缺失 |

### 七、舒张压特征

| 列名 | 含义 |
|------|------|
| `dbp_mean_6h` | 前 6 小时平均舒张压 |
| `dbp_min_6h` | 前 6 小时最低舒张压 |
| `dbp_max_6h` | 前 6 小时最高舒张压 |
| `dbp_std_6h` | 前 6 小时舒张压标准差 |
| `dbp_count_6h` | 前 6 小时舒张压记录数 |
| `dbp_missing_6h` | 前 6 小时是否完全没有舒张压记录；`1`=缺失 |

### 八、平均动脉压特征

| 列名 | 含义 |
|------|------|
| `mbp_mean_6h` | 前 6 小时平均动脉压 |
| `mbp_min_6h` | 前 6 小时最低平均动脉压 |
| `mbp_max_6h` | 前 6 小时最高平均动脉压 |
| `mbp_std_6h` | 前 6 小时平均动脉压标准差 |
| `mbp_count_6h` | 前 6 小时平均动脉压记录数 |
| `mbp_missing_6h` | 前 6 小时是否完全没有平均动脉压记录；`1`=缺失 |

### 九、呼吸频率特征

| 列名 | 含义 |
|------|------|
| `resp_rate_mean_6h` | 前 6 小时平均呼吸频率 |
| `resp_rate_min_6h` | 前 6 小时最低呼吸频率 |
| `resp_rate_max_6h` | 前 6 小时最高呼吸频率 |
| `resp_rate_std_6h` | 前 6 小时呼吸频率标准差 |
| `resp_rate_count_6h` | 前 6 小时呼吸频率记录数 |
| `resp_rate_missing_6h` | 前 6 小时是否完全没有呼吸频率记录；`1`=缺失 |

### 十、体温特征

| 列名 | 含义 |
|------|------|
| `temperature_mean_6h` | 前 6 小时平均体温，单位摄氏度 |
| `temperature_min_6h` | 前 6 小时最低体温 |
| `temperature_max_6h` | 前 6 小时最高体温 |
| `temperature_std_6h` | 前 6 小时体温标准差 |
| `temperature_count_6h` | 前 6 小时体温记录数 |
| `temperature_missing_6h` | 前 6 小时是否完全没有体温记录；`1`=缺失 |

### 十一、血氧饱和度特征

| 列名 | 含义 |
|------|------|
| `spo2_mean_6h` | 前 6 小时平均血氧饱和度 |
| `spo2_min_6h` | 前 6 小时最低血氧饱和度 |
| `spo2_max_6h` | 前 6 小时最高血氧饱和度 |
| `spo2_std_6h` | 前 6 小时血氧饱和度标准差 |
| `spo2_count_6h` | 前 6 小时血氧饱和度记录数 |
| `spo2_missing_6h` | 前 6 小时是否完全没有血氧饱和度记录；`1`=缺失 |

### 十二、GCS 特征

| 列名 | 含义 |
|------|------|
| `gcs_chart_rows_6h` | 前 6 小时匹配到多少个 GCS 记录时点 |
| `gcs_mean_6h` | 前 6 小时平均 GCS |
| `gcs_min_6h` | 前 6 小时最低 GCS |
| `gcs_max_6h` | 前 6 小时最高 GCS |
| `gcs_std_6h` | 前 6 小时 GCS 标准差 |
| `gcs_latest_6h` | 前 6 小时最近一次 GCS |
| `gcs_count_6h` | 前 6 小时 GCS 记录数 |
| `gcs_unable_flag_6h` | 前 6 小时是否出现无法正常 verbal 评分的情况；`1`=是 |
| `gcs_missing_6h` | 前 6 小时是否完全没有 GCS 记录；`1`=缺失 |

### 十三、24 小时实验室特征总体规则

实验室都来自 `prediction_time` 前 24 小时。

这些后缀的意思统一如下：

| 后缀 | 含义 |
|------|------|
| `_latest_24h` | 前 24 小时最近一次检测值 |
| `_min_24h` | 前 24 小时最小值 |
| `_max_24h` | 前 24 小时最大值 |
| `_mean_24h` | 前 24 小时平均值 |
| `_count_24h` | 前 24 小时记录数 |
| `_missing_24h` | 前 24 小时是否完全缺失；`1`=缺失 |

另外：

| 列名 | 含义 |
|------|------|
| `lab_event_rows_24h` | 前 24 小时总共匹配到多少条实验室记录 |

### 十四、24 小时实验室变量名前缀含义

| 前缀 | 含义 |
|------|------|
| `albumin` | 白蛋白 |
| `aniongap` | 阴离子间隙 |
| `bicarbonate` | 碳酸氢根 |
| `calcium` | 钙 |
| `chloride` | 氯 |
| `wbc` | 白细胞 |
| `hemoglobin` | 血红蛋白 |
| `platelet` | 血小板 |
| `creatinine` | 肌酐 |
| `glucose` | 葡萄糖 |
| `bun` | 尿素氮 |
| `sodium` | 钠 |
| `potassium` | 钾 |
| `bilirubin_total` | 总胆红素 |
| `lactate` | 乳酸 |
| `ph` | 血液 pH |

例如：

- `creatinine_latest_24h` = 前 24 小时最近一次肌酐
- `lactate_max_24h` = 前 24 小时最高乳酸
- `wbc_missing_24h` = 前 24 小时白细胞是否完全缺失

### 十五、尿量特征

| 列名 | 含义 |
|------|------|
| `urine_output_6h` | 前 6 小时尿量总和 |
| `urine_count_6h` | 前 6 小时尿量记录数 |
| `urine_missing_6h` | 前 6 小时尿量是否完全缺失；`1`=缺失 |
| `urine_output_24h` | 前 24 小时尿量总和 |
| `urine_count_24h` | 前 24 小时尿量记录数 |
| `urine_missing_24h` | 前 24 小时尿量是否完全缺失；`1`=缺失 |

### 十六、通气特征

| 列名 | 含义 |
|------|------|
| `ventilation_chart_rows_6h` | 前 6 小时匹配到多少条通气/吸氧相关记录 |
| `invasive_vent_flag_6h` | 前 6 小时是否出现有创机械通气；`1`=是 |
| `noninvasive_vent_flag_6h` | 前 6 小时是否出现无创通气；`1`=是 |
| `hfnc_flag_6h` | 前 6 小时是否出现高流量鼻导管；`1`=是 |
| `tracheostomy_flag_6h` | 前 6 小时是否出现气切相关通气；`1`=是 |
| `any_oxygen_support_flag_6h` | 前 6 小时是否出现任意吸氧/通气支持；`1`=是 |
| `latest_ventilation_status_6h` | 前 6 小时最近一次记录到的通气状态类别 |

### 十七、共病特征

| 列名 | 含义 |
|------|------|
| `charlson_comorbidity_index` | Charlson 共病指数，总分越高通常表示基础病负担越重 |
| `charlson_missing` | 这次住院是否没有成功匹配到 Charlson 信息；`1`=缺失 |

## 精简特征版说明

生成脚本：

- [build_problem1_24h_compact_dataset.py](/home/jack/桌面/libang_medical/algo/build_problem1_24h_compact_dataset.py)

输出文件：

- [24h_early_warning_dataset_compact.csv](/home/jack/桌面/libang_medical/algo/problem1_output/datasets/24h_early_warning_dataset_compact.csv)
- [24h_early_warning_dataset_compact_summary.json](/home/jack/桌面/libang_medical/algo/problem1_output/metadata/24h_early_warning_dataset_compact_summary.json)

当前精简版特点：

- 样本数不变：`4320`
- 标签分布不变：`2160` 正样本，`2160` 负样本
- 列数减少到：`49`

这版精简规则是：

- 删除 `race_group`
- 删除高缺失实验室：`albumin / bilirubin_total / lactate / ph`
- 通气只保留 `invasive_vent_flag_6h`
- 所有带范围统计的变量只保留 `latest`
- 缺失标记列继续保留

运行方法：

```bash
conda activate sepsis
python /home/jack/桌面/libang_medical/algo/build_problem1_24h_compact_dataset.py
```

## 运行方法

```bash
conda activate sepsis
python /home/jack/桌面/libang_medical/algo/build_problem1_24h_full_dataset.py
```

## 问题 1 训练流程

训练脚本：

- [train_problem1_models.py](/home/jack/桌面/libang_medical/algo/train_problem1_models.py)

采用的流程是标准的数模/机器学习基线流程：

1. 读取精简版训练表
2. 按 `8:2` 划分训练集和测试集
3. 对数值特征做缺失值填补
4. 对类别特征做众数填补和 One-Hot 编码
5. 训练 2 个基线模型：
   - Logistic Regression
   - Random Forest
6. 在训练集内部对 `XGBoost` 做 `5-fold CV + RandomizedSearchCV` 调参
7. 用调参后的最优 `XGBoost` 在完整训练集上重训
8. 固定分类阈值为 `0.5`
9. 在测试集上评估基线模型和调参后的 `XGBoost`，并输出最终结果、预测结果、特征重要性和曲线图

数据划分：

- 训练集：`3456`
- 测试集：`864`

说明：

- 当前精简版数据中 `subject_id` 与 `stay_id` 都是一行一个唯一值，所以这次按样本行划分不会把同一个病人拆到不同集合。
- 当前这版没有单独验证集，因此阈值不再调优，统一固定为 `0.5`。
- `XGBoost` 的参数选择不依赖测试集，而是在训练集内部通过 `5-fold CV` 完成。
- 当前最终主模型固定为“调参后的 `XGBoost`”。

运行方法：

```bash
conda activate sepsis
python /home/jack/桌面/libang_medical/algo/train_problem1_models.py
```

训练输出目录：

- [problem1_model_output](/home/jack/桌面/libang_medical/algo/problem1_model_output)

主要输出文件：

- [training_summary.json](/home/jack/桌面/libang_medical/algo/problem1_model_output/training_summary.json)
- [model_comparison.csv](/home/jack/桌面/libang_medical/algo/problem1_model_output/model_comparison.csv)
- [xgboost_cv_results.csv](/home/jack/桌面/libang_medical/algo/problem1_model_output/xgboost_cv_results.csv)
- [xgboost_best_params.json](/home/jack/桌面/libang_medical/algo/problem1_model_output/xgboost_best_params.json)
- [best_model.joblib](/home/jack/桌面/libang_medical/algo/problem1_model_output/best_model.joblib)
- [best_model_feature_importance.csv](/home/jack/桌面/libang_medical/algo/problem1_model_output/best_model_feature_importance.csv)
- [best_model_test_predictions.csv](/home/jack/桌面/libang_medical/algo/problem1_model_output/best_model_test_predictions.csv)
- [roc_curves.png](/home/jack/桌面/libang_medical/algo/problem1_model_output/roc_curves.png)
- [pr_curves.png](/home/jack/桌面/libang_medical/algo/problem1_model_output/pr_curves.png)

当前这次训练的结果：

- 最终主模型：`XGBoost (5-fold CV tuned)`
- 训练集内部 `5-fold CV` 最优 `ROC-AUC`：`0.8259`
- 训练集内部 `5-fold CV` 最优 `PR-AUC`：`0.8288`
- 测试集 `ROC-AUC`：`0.8465`
- 测试集 `PR-AUC`：`0.8488`
- 测试集 `Accuracy`：`0.7639`
- 测试集 `Precision`：`0.7627`
- 测试集 `Recall`：`0.7662`
- 测试集 `F1`：`0.7644`
- 固定阈值：`0.5`

### 结果解释

这组结果说明：

- 当前这版经过 `5-fold CV` 调参后的 `XGBoost` 仍然能较稳定地区分“未来 24 小时内会发生 sepsis”和“不会发生 sepsis”的样本。
- 相比更宽的旧特征集，排序能力略有下降，但模型更简单、更容易解释。
- 因为阈值固定为 `0.5`，这版的精确率和召回率更接近平衡状态，没有明显偏向“极度多报”或“极度少报”。
- 这次调参是按训练集内部 `CV ROC-AUC` 选参数，不依赖测试集，因此流程上更规范。

最优模型测试集混淆矩阵：

- 真负例 `TN = 329`
- 假正例 `FP = 103`
- 假负例 `FN = 101`
- 真正例 `TP = 331`

这些数字可以直观理解为：

- 在测试集 `864` 条样本里，模型正确识别了 `331` 条会在未来 24 小时内发生 sepsis 的样本。
- 同时漏掉了 `101` 条本应预警但没有预警的样本。
- 对于不会发生 sepsis 的样本，模型正确判成阴性的有 `329` 条，误报成阳性的有 `103` 条。

各指标的含义：

- `ROC-AUC = 0.8465`
  - 说明模型整体区分正负样本的能力仍然较强。
  - 可以粗略理解为：随机抽一个正样本和一个负样本，模型大约有 `84.7%` 的概率把正样本排在更高风险。

- `PR-AUC = 0.8488`
  - 说明模型在“尽量找出阳性样本”和“减少误报”之间的综合表现较好。
  - 对早期预警任务，这个指标通常比单看准确率更有参考价值。

- `Accuracy = 0.7639`
  - 说明测试集上大约 `76.4%` 的样本被判对。
  - 但准确率不能单独看，因为分类任务里它会受样本比例影响。

- `Precision = 0.7627`
  - 说明模型判为“未来 24 小时会发生 sepsis”的样本里，大约 `76.3%` 最后真的会发生。
  - 说明当前固定 `0.5` 阈值下，误报控制得相对较好。

- `Recall = 0.7662`
  - 说明真正会发生 sepsis 的样本里，模型大约能提前识别出 `76.6%`。
  - 这表示当前 `8:2` 划分下，固定 `0.5` 阈值仍能抓住大部分阳性样本，但没有明显偏向激进预警。

- `F1 = 0.7644`
  - 这是 `Precision` 和 `Recall` 的综合指标。
  - 这次结果说明整体平衡性较好。

- `阈值 = 0.5`
  - 模型输出的是一个 `0~1` 的风险概率。
  - 当前规则是：当预测概率 `>= 0.5` 时，判为阳性；否则判为阴性。
  - 这个阈值是人为固定的，不再通过验证集调优。

### 关于 1:1 平衡采样的解释

当前训练集和测试集是人为做成的：

- 正样本 `2160`
- 负样本 `2160`

也就是：

- 数据里的 sepsis 比例被人为设成了 `50%`

这样做的目的，是让模型训练和模型对比更稳定，避免负样本过多把模型“淹没”掉。

但这不代表真实 ICU 场景下，脓毒症患病率真的是 `50%`。

因此：

- `ROC-AUC` 和 `PR-AUC` 仍然有参考价值
- 但 `Accuracy / Precision / Recall / 最优阈值`
  - 主要反映的是这张平衡测试集上的表现
  - 不能直接等同于真实 ICU 全人群部署后的报警效果

如果后面要更贴近真实临床场景，应该进一步做：

- 用接近真实患病率的数据重新测试
- 重新选择阈值
- 必要时做概率校准

### 重要特征怎么解释

当前最优模型是 `XGBoost`，特征重要性文件在：

- [best_model_feature_importance.csv](/home/jack/桌面/libang_medical/algo/problem1_model_output/best_model_feature_importance.csv)

需要先注意一件事：

- `XGBoost` 的特征重要性表示“这个特征在树分裂时有多常用、多有区分力”
- 它不等于“这个特征越大风险一定越高”
- 尤其是类别特征和缺失标记，重要性高通常表示“能把人群分开”，不一定表示单调关系

下面是当前这版里最值得解释的几类特征。

#### 1. 有创机械通气：`invasive_vent_flag_6h`

这是当前最重要的单个特征。

这版里：

- 阴性样本均值约 `0.171`
- 阳性样本均值约 `0.494`

因为它是 `0/1` 变量，所以均值可以理解成比例。也就是：

- 阴性样本约 `17.1%` 在预测时刻前 6 小时内有过有创机械通气
- 阳性样本约 `49.4%` 有过有创机械通气

这说明：

- 如果病人在预测时刻前已经需要有创机械通气，通常表示病情已经更重，未来 24 小时内发展成 sepsis 的风险更高。

#### 2. GCS：`gcs_latest_6h`

`GCS` 是意识状态评分，越低说明意识越差。

这版数据里：

- 阴性样本 `gcs_latest_6h` 均值约 `14.21`
- 阳性样本 `gcs_latest_6h` 均值约 `12.67`

这说明：

- 脓毒症发生前 24 小时内，阳性样本更容易出现意识状态下降
- `GCS` 低是一个比较直接的恶化信号

#### 3. 实验室“缺失标记”也很重要

比如：

- `glucose_missing_24h`
- `sodium_missing_24h`
- `creatinine_missing_24h`

这些列的意思不是“血糖/钠/肌酐异常”，而是：

- 在预测时刻前 24 小时，这项检查有没有做

这版里：

- `glucose_missing_24h`：阴性约 `15.0%` 缺失，阳性约 `4.8%` 缺失
- `sodium_missing_24h`：阴性约 `13.5%` 缺失，阳性约 `4.4%` 缺失
- `creatinine_missing_24h`：阴性约 `10.3%` 缺失，阳性约 `4.2%` 缺失

这说明：

- 阳性样本更常被抽这些化验
- “是否被医生频繁检查”本身就是严重程度和感染怀疑程度的一个信号

所以这类特征重要，不是因为“缺失更危险”，而是因为：

- 不缺失往往意味着病人被更密切地监测

#### 4. `BUN`：`bun_latest_24h`

`BUN` 是尿素氮，常用来反映肾功能、代谢状态和容量状态。

这版里：

- 阴性样本 `bun_latest_24h` 均值约 `20.75`
- 阳性样本 `bun_latest_24h` 均值约 `25.40`

这说明：

- 阳性样本在发病前更容易出现肾功能负担加重、代谢异常或全身状态变差

它不是 sepsis 特异指标，但对重症恶化有较强提示作用。

#### 5. 呼吸频率：`resp_rate_latest_6h`

这版里：

- 阴性样本 `resp_rate_latest_6h` 均值约 `18.49`
- 阳性样本 `resp_rate_latest_6h` 均值约 `20.30`

这说明：

- 阳性样本整体呼吸更快
- 这和感染、代谢性酸中毒、呼吸代偿、全身炎症反应都相符

呼吸频率通常是早期预警里很有价值的生命体征。

#### 6. 24 小时尿量：`urine_output_24h`

这版里：

- 阴性样本均值约 `1320.6`
- 阳性样本均值约 `1725.8`

这个结果不能简单解释成“尿越多越危险”。

更合理的理解是：

- 它可能同时反映了更积极的液体管理、导尿监测、更重症的治疗过程
- 也可能说明模型在捕捉“监测和治疗强度”

因此：

- 这类治疗相关特征要谨慎解释
- 它们有预测价值，但不一定能直接当作病理机制结论

#### 7. 其他仍然有用的特征

在这版精简模型里，下面这些特征也排在前列：

- `charlson_comorbidity_index`
- `sodium_latest_24h`
- `bicarbonate_latest_24h`
- `platelet_latest_24h`
- `heart_rate_latest_6h`
- `temperature_latest_6h`
- `wbc_latest_24h`

这些变量的共同点是：

- 既覆盖了病人的基础病负担
- 也覆盖了循环、呼吸、代谢和炎症状态

其中一些方向性比较直观：

- `heart_rate_latest_6h`：阳性样本均值约 `85.22`，高于阴性样本 `81.17`
- `temperature_latest_6h`：阳性样本均值约 `37.05`，高于阴性样本 `36.84`
- `wbc_latest_24h`：阳性样本均值约 `12.06`，高于阴性样本 `11.07`

这和感染前期常见的心率加快、体温升高、炎症反应增强是一致的。

## 这版的限制

这只是第一版，不是终版。

当前只用了：

- 静态信息
- 6 小时生命体征
- 6 小时 GCS
- 实验室指标
- 尿量
- 通气
- 共病

还没有加入：

- 升压药
- 更细的单项共病
- 更多实验室指标
- 更复杂的时序特征

另外需要注意：

- 当前数据集是 `1:1` 采样平衡后的训练集，适合做建模比较，但不代表真实 ICU 场景下的脓毒症患病率。
- 目前还是单一 `24h` 预警版本，后面如果做完整课题，建议再扩展 `2h / 6h / 12h / 48h` 多个 horizon。

下一步如果继续做，会优先把这些新特征真正接到分类模型训练里。
