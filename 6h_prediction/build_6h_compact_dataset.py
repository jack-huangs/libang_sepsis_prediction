#!/usr/bin/env python3
"""从 6h full 数据集中生成 compact 精简版数据集。"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


OUTPUT_ROOT = Path(__file__).resolve().parent / "6h_data"
DATASET_DIR = OUTPUT_ROOT / "datasets"
METADATA_DIR = OUTPUT_ROOT / "metadata"
FULL_DATASET = DATASET_DIR / "6h_data_full.csv"
COMPACT_DATASET = DATASET_DIR / "6h_data_compact.csv"
COMPACT_SUMMARY = METADATA_DIR / "6h_data_compact.json"


COMPACT_COLUMNS = [
    # 标识与标签
    "subject_id", "hadm_id", "stay_id", "prediction_time", "label",
    # 静态特征
    "gender", "anchor_age", "admission_type", "first_careunit",
    "charlson_comorbidity_index", "charlson_missing",
    # 生命体征 6h
    "heart_rate_latest_6h", "heart_rate_missing_6h",
    "sbp_latest_6h", "sbp_missing_6h",
    "mbp_latest_6h", "mbp_missing_6h",
    "resp_rate_latest_6h", "resp_rate_missing_6h",
    "temperature_latest_6h", "temperature_missing_6h",
    "spo2_latest_6h", "spo2_missing_6h",
    # GCS 6h
    "gcs_latest_6h", "gcs_unable_flag_6h", "gcs_missing_6h",
    # 实验室 24h（筛选后的核心指标）
    "aniongap_latest_24h", "aniongap_missing_24h",
    "bicarbonate_latest_24h", "bicarbonate_missing_24h",
    "wbc_latest_24h", "wbc_missing_24h",
    "platelet_latest_24h", "platelet_missing_24h",
    "creatinine_latest_24h", "creatinine_missing_24h",
    "glucose_latest_24h", "glucose_missing_24h",
    "bun_latest_24h", "bun_missing_24h",
    "sodium_latest_24h", "sodium_missing_24h",
    "potassium_latest_24h", "potassium_missing_24h",
    # 尿量
    "urine_output_6h", "urine_output_24h",
    "urine_missing_6h", "urine_missing_24h",
    # 通气支持
    "invasive_vent_flag_6h",
]


def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FULL_DATASET)

    missing = [c for c in COMPACT_COLUMNS if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing columns in full dataset: {missing}")

    compact = df[COMPACT_COLUMNS].copy()
    compact.to_csv(COMPACT_DATASET, index=False)

    summary = {
        "source": str(FULL_DATASET),
        "output": str(COMPACT_DATASET),
        "rows": int(len(compact)),
        "columns_before_encoding": len(COMPACT_COLUMNS) - 5,  # 减去 ID+label
        "label_distribution": {
            "positive": int(compact["label"].sum()),
            "negative": int((compact["label"] == 0).sum()),
        },
        "columns": COMPACT_COLUMNS,
    }
    COMPACT_SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Compact dataset: {len(compact):,} rows × {len(COMPACT_COLUMNS)} cols")
    print(f"Saved to: {COMPACT_DATASET}")


if __name__ == "__main__":
    main()
