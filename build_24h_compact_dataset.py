#!/usr/bin/env python3
"""从 full 版 24 小时脓毒症预警数据集中生成 compact 精简版数据集。"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


# 这里定义这个脚本会用到的输入和输出路径。
# 这个脚本不负责从原始 MIMIC 数据里重新提取特征，
# 它只是从已经做好的 full 数据集中挑出一部分核心列。
OUTPUT_ROOT = Path("/home/jack/妗岄潰/libang_medical/algo/problem1_output")
DATASET_DIR = OUTPUT_ROOT / "datasets"
METADATA_DIR = OUTPUT_ROOT / "metadata"
FULL_DATASET = DATASET_DIR / "24h_early_warning_dataset_full.csv"
COMPACT_DATASET = DATASET_DIR / "24h_early_warning_dataset_compact.csv"
COMPACT_SUMMARY = METADATA_DIR / "24h_early_warning_dataset_compact_summary.json"


COMPACT_COLUMNS = [
    # 样本标识列和标签列。
    # 每一行都表示一个 ICU stay 在某个 prediction_time 下的预测样本。
    "subject_id",
    "hadm_id",
    "stay_id",
    "prediction_time",
    "label",
    # 静态特征：病人的基础信息，短时间内通常不会变化。
    "gender",
    "anchor_age",
    "admission_type",
    "first_careunit",
    "charlson_comorbidity_index",
    "charlson_missing",
    # 生命体征特征：这里只保留最近一次值和缺失标记。
    "heart_rate_latest_6h",
    "heart_rate_missing_6h",
    "sbp_latest_6h",
    "sbp_missing_6h",
    "mbp_latest_6h",
    "mbp_missing_6h",
    "resp_rate_latest_6h",
    "resp_rate_missing_6h",
    "temperature_latest_6h",
    "temperature_missing_6h",
    "spo2_latest_6h",
    "spo2_missing_6h",
    # GCS 特征：反映意识状态相关信息。
    "gcs_latest_6h",
    "gcs_unable_flag_6h",
    "gcs_missing_6h",
    # 实验室指标：同样只保留最近一次值和缺失标记。
    "aniongap_latest_24h",
    "aniongap_missing_24h",
    "bicarbonate_latest_24h",
    "bicarbonate_missing_24h",
    "wbc_latest_24h",
    "wbc_missing_24h",
    "platelet_latest_24h",
    "platelet_missing_24h",
    "creatinine_latest_24h",
    "creatinine_missing_24h",
    "glucose_latest_24h",
    "glucose_missing_24h",
    "bun_latest_24h",
    "bun_missing_24h",
    "sodium_latest_24h",
    "sodium_missing_24h",
    "potassium_latest_24h",
    "potassium_missing_24h",
    # 尿量特征：保留 6 小时和 24 小时窗口内的总尿量。
    "urine_output_6h",
    "urine_output_24h",
    "urine_missing_6h",
    "urine_missing_24h",
    # 通气支持特征：这里只保留最核心的有创通气标记。
    "invasive_vent_flag_6h",
]


def main() -> None:
    # 如果输出目录不存在，就先创建出来，避免保存文件时报错。
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    # 读取上一步已经生成好的 full 数据集。
    df = pd.read_csv(FULL_DATASET)

    # 检查我们想保留的列是否都存在。
    # 如果这里报错，通常说明上游 full 数据集的列结构发生了变化。
    missing = [c for c in COMPACT_COLUMNS if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing columns in full dataset: {missing}")

    # 只保留 COMPACT_COLUMNS 中定义的列，生成 compact 数据集。
    compact = df[COMPACT_COLUMNS].copy()
    compact.to_csv(COMPACT_DATASET, index=False)

    # 保存一个简要说明文件，方便之后快速查看本次导出的结果。
    summary = {
        "source_dataset": str(FULL_DATASET),
        "output_dataset": str(COMPACT_DATASET),
        "n_rows": int(len(compact)),
        "n_columns": int(len(compact.columns)),
        "label_distribution": compact["label"].value_counts().to_dict(),
        "columns": COMPACT_COLUMNS,
    }
    COMPACT_SUMMARY.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


# 只有直接运行当前文件时，main() 才会执行。
# 如果这个文件被别的脚本 import，就不会自动开始处理。
if __name__ == "__main__":
    main()
