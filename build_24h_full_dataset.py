#!/usr/bin/env python3
"""基于 MIMIC-IV 构建 ICU 脓毒症早期预警数据集的第一版脚本。

这份脚本的核心目标是：
1. 先定义研究队列；
2. 再构建正负样本标签；
3. 然后从多个原始表中提取特征；
4. 最后把所有特征合并成一个 full 数据集。
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


# 基础路径配置：
# BASE_DIR 是作者本机上的总目录；
# MIMIC_IV_DIR 指向原始 MIMIC-IV 数据；
# SEPSIS_POSITIVE_CSV 指向提前生成好的 sepsis 阳性患者表；
# OUTPUT_ROOT 是本脚本输出结果的目录。
BASE_DIR = Path("/home/jack/妗岄潰/libang_medical")
MIMIC_IV_DIR = BASE_DIR / "mimic-iv-3.1"
SEPSIS_POSITIVE_CSV = (
    BASE_DIR / "sepsisData-mimic-iv" / "output" / "sepsis3_patients.csv"
)
OUTPUT_ROOT = BASE_DIR / "algo" / "problem1_output"
DATASET_DIR = OUTPUT_ROOT / "datasets"
INTERMEDIATE_DIR = OUTPUT_ROOT / "intermediate"
LABEL_DIR = INTERMEDIATE_DIR / "labels"
FEATURE_DIR = INTERMEDIATE_DIR / "features"
METADATA_DIR = OUTPUT_ROOT / "metadata"

LABEL_TABLE_PATH = LABEL_DIR / "24h_label_table.csv"
VITALS_FEATURES_PATH = FEATURE_DIR / "24h_vitals_features.csv"
GCS_FEATURES_PATH = FEATURE_DIR / "24h_gcs_features.csv"
LAB_FEATURES_PATH = FEATURE_DIR / "24h_lab_features.csv"
URINE_FEATURES_PATH = FEATURE_DIR / "24h_urine_features.csv"
VENTILATION_FEATURES_PATH = FEATURE_DIR / "24h_ventilation_features.csv"
CHARLSON_FEATURES_PATH = FEATURE_DIR / "24h_charlson_features.csv"
FULL_DATASET_PATH = DATASET_DIR / "24h_early_warning_dataset_full.csv"
FULL_SUMMARY_PATH = METADATA_DIR / "24h_early_warning_dataset_full_summary.json"

# 任务设定：
# 观测窗 = prediction_time 前 6 小时
# 预测窗 = prediction_time 后 24 小时
OBS_WINDOW_HOURS = 6
HORIZON_HOURS = 24
RANDOM_SEED = 42

# 下面这些 itemid 是在 MIMIC-IV 中对应指标的编码。
# 后面的 SQL 会根据这些编码去 chartevents / labevents / outputevents 里筛数据。
CHARTEVENTS_ITEMIDS = [
    220045,  # heart rate
    220179, 220050, 225309,  # sbp
    220180, 220051, 225310,  # dbp
    220052, 220181, 225312,  # mbp
    220210, 224690,  # respiratory rate
    223761, 223762,  # temperature f/c
    220277,  # spo2
]

GCS_ITEMIDS = [
    223901,  # motor
    223900,  # verbal
    220739,  # eyes
]

LAB_ITEMIDS = [
    50862,  # albumin
    50868,  # anion gap
    50882,  # bicarbonate
    50893,  # calcium
    50902,  # chloride
    51301,  # wbc
    51222,  # hemoglobin
    51265,  # platelet
    50912,  # creatinine
    50931,  # glucose
    51006,  # bun
    50983,  # sodium
    50971,  # potassium
    50885,  # bilirubin_total
    50813,  # lactate
    50820,  # ph
]

URINE_OUTPUT_ITEMIDS = [
    226559,
    226560,
    226561,
    226584,
    226563,
    226564,
    226565,
    226567,
    226557,
    226558,
    227488,
    227489,
]

VENTILATION_ITEMIDS = [
    226732,  # oxygen delivery device
    223849,  # ventilator_mode
    229314,  # ventilator_mode_hamilton
]


def build_cohort(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """构建研究队列。

    这里会从原始 MIMIC-IV 表中筛出：
    1. 成年患者；
    2. 每个病人的第一次 ICU stay；
    3. ICU 停留时间至少能支持观测窗的样本。
    """
    icustays_path = str(MIMIC_IV_DIR / "icu" / "icustays.csv.gz")
    admissions_path = str(MIMIC_IV_DIR / "hosp" / "admissions.csv.gz")
    patients_path = str(MIMIC_IV_DIR / "hosp" / "patients.csv.gz")

    # 这里直接用 DuckDB 读取 csv.gz，并用 SQL 做 join 和过滤。
    query = f"""
    WITH icu AS (
        SELECT
            subject_id,
            hadm_id,
            stay_id,
            first_careunit,
            CAST(intime AS TIMESTAMP) AS icu_intime,
            CAST(outtime AS TIMESTAMP) AS icu_outtime,
            los * 24.0 AS icu_los_hours,
            ROW_NUMBER() OVER (
                PARTITION BY subject_id
                ORDER BY CAST(intime AS TIMESTAMP)
            ) AS rn
        FROM read_csv_auto('{icustays_path}')
    ),
    adm AS (
        SELECT
            subject_id,
            hadm_id,
            CAST(admittime AS TIMESTAMP) AS admittime,
            CAST(dischtime AS TIMESTAMP) AS dischtime,
            admission_type,
            race
        FROM read_csv_auto('{admissions_path}')
    ),
    pat AS (
        SELECT
            subject_id,
            gender,
            anchor_age
        FROM read_csv_auto('{patients_path}')
    )
    SELECT
        icu.subject_id,
        icu.hadm_id,
        icu.stay_id,
        pat.gender,
        pat.anchor_age,
        adm.admission_type,
        adm.race,
        icu.first_careunit,
        adm.admittime,
        adm.dischtime,
        icu.icu_intime,
        icu.icu_outtime,
        icu.icu_los_hours
    FROM icu
    INNER JOIN pat
        ON icu.subject_id = pat.subject_id
    LEFT JOIN adm
        ON icu.hadm_id = adm.hadm_id
    WHERE
        icu.rn = 1
        AND pat.anchor_age >= 18
        AND icu.icu_los_hours >= {OBS_WINDOW_HOURS}
    """
    return con.execute(query).fetchdf()


def collapse_race(value: object) -> str:
    """把原始 race 字段归并成较少的类别，方便后续使用。"""
    text = str(value).strip().upper()
    if not text or text == "NAN":
        return "UNKNOWN"
    if "WHITE" in text:
        return "WHITE"
    if "BLACK" in text:
        return "BLACK"
    if "ASIAN" in text:
        return "ASIAN"
    if "HISPANIC" in text or "LATINO" in text:
        return "HISPANIC_LATINO"
    if "UNKNOWN" in text or "UNABLE" in text:
        return "UNKNOWN"
    return "OTHER"


def build_label_table(cohort_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """构建标签表。

    正样本：
    - 有 sepsis onset
    - prediction_time = onset_time - 24h

    负样本：
    - 没有 sepsis onset
    - 用 1:1 方式抽样
    - 并尽量让 prediction_time 距 ICU 入科时间的分布和正样本相似
    """
    sepsis_df = pd.read_csv(SEPSIS_POSITIVE_CSV)
    sepsis_df["suspected_infection_time"] = pd.to_datetime(
        sepsis_df["suspected_infection_time"], errors="coerce"
    )
    sepsis_df["sofa_time"] = pd.to_datetime(sepsis_df["sofa_time"], errors="coerce")
    sepsis_df["onset_time"] = sepsis_df[
        ["suspected_infection_time", "sofa_time"]
    ].max(axis=1)
    sepsis_onset = sepsis_df[["subject_id", "stay_id", "onset_time"]].copy()

    cohort = cohort_df.copy()
    for col in ["admittime", "dischtime", "icu_intime", "icu_outtime"]:
        cohort[col] = pd.to_datetime(cohort[col], errors="coerce")

    merged = cohort.merge(
        sepsis_onset, on=["subject_id", "stay_id"], how="left", validate="one_to_one"
    )
    merged["race_group"] = merged["race"].map(collapse_race)

    # 正样本必须满足：
    # 1. onset_time 存在
    # 2. onset_time 至少晚于 ICU 入科 + 24h 预测窗 + 6h 观测窗
    # 3. onset_time 不能超过 ICU 出科时间
    merged["positive_eligible"] = (
        merged["onset_time"].notna()
        & (merged["onset_time"] >= merged["icu_intime"] + pd.Timedelta(hours=HORIZON_HOURS + OBS_WINDOW_HOURS))
        & (merged["onset_time"] <= merged["icu_outtime"])
    )

    pos = merged.loc[merged["positive_eligible"]].copy()
    pos["label"] = 1
    pos["prediction_time"] = pos["onset_time"] - pd.Timedelta(hours=HORIZON_HOURS)
    pos["observation_start"] = pos["prediction_time"] - pd.Timedelta(hours=OBS_WINDOW_HOURS)
    pos["prediction_offset_hours"] = (
        (pos["prediction_time"] - pos["icu_intime"]).dt.total_seconds() / 3600.0
    )

    neg_candidates = merged.loc[merged["onset_time"].isna()].copy()
    neg_candidates["max_prediction_offset_hours"] = (
        neg_candidates["icu_los_hours"] - OBS_WINDOW_HOURS
    )
    neg_candidates = neg_candidates.loc[
        neg_candidates["max_prediction_offset_hours"] >= 0
    ].copy()

    pos_offsets = pos["prediction_offset_hours"].to_numpy()
    rng = np.random.default_rng(RANDOM_SEED)

    # 负样本采样逻辑：
    # 让负样本的 prediction_time 相对 ICU 入科的时间偏移，
    # 尽量参考正样本已有的 offset 分布。
    sampled_neg_rows = []
    shuffled = neg_candidates.sample(frac=1.0, random_state=RANDOM_SEED)
    for _, row in shuffled.iterrows():
        valid_offsets = pos_offsets[pos_offsets <= row["max_prediction_offset_hours"]]
        if len(valid_offsets) == 0:
            continue
        sampled_offset = float(rng.choice(valid_offsets))
        row = row.copy()
        row["label"] = 0
        row["prediction_offset_hours"] = sampled_offset
        row["prediction_time"] = row["icu_intime"] + pd.Timedelta(hours=sampled_offset)
        row["observation_start"] = row["prediction_time"] - pd.Timedelta(hours=OBS_WINDOW_HOURS)
        sampled_neg_rows.append(row)
        if len(sampled_neg_rows) >= len(pos):
            break

    neg = pd.DataFrame(sampled_neg_rows)
    if neg.empty:
        raise RuntimeError("No valid negative samples were constructed.")

    label_cols = [
        "subject_id",
        "hadm_id",
        "stay_id",
        "gender",
        "anchor_age",
        "admission_type",
        "race",
        "race_group",
        "first_careunit",
        "admittime",
        "dischtime",
        "icu_intime",
        "icu_outtime",
        "icu_los_hours",
        "onset_time",
        "prediction_time",
        "observation_start",
        "prediction_offset_hours",
        "label",
    ]
    labels = pd.concat([pos[label_cols], neg[label_cols]], ignore_index=True)
    labels = labels.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    summary = {
        "cohort_rows": int(len(cohort)),
        "positive_eligible_rows": int(len(pos)),
        "negative_sampled_rows": int(len(neg)),
        "final_rows": int(len(labels)),
        "final_positive_rows": int(labels["label"].sum()),
        "final_negative_rows": int((labels["label"] == 0).sum()),
    }
    return labels, summary


def extract_vitals_features(
    con: duckdb.DuckDBPyConnection, labels_df: pd.DataFrame
) -> pd.DataFrame:
    """从 chartevents 提取 6 小时生命体征特征。"""
    chartevents_path = str(MIMIC_IV_DIR / "icu" / "chartevents.csv.gz")
    con.register("labels_df", labels_df)

    itemid_list = ", ".join(str(x) for x in CHARTEVENTS_ITEMIDS)
    # 提取思路：
    # 1. 先按 observation_start ~ prediction_time 截取记录；
    # 2. 再为每个样本聚合出 latest / mean / min / max / std / count。
    query = f"""
    WITH raw AS (
        SELECT
            l.subject_id,
            l.stay_id,
            l.prediction_time,
            ce.charttime,
            AVG(
                CASE WHEN itemid = 220045 AND valuenum > 0 AND valuenum < 300
                THEN valuenum END
            ) AS heart_rate,
            AVG(
                CASE
                    WHEN itemid IN (220179, 220050, 225309)
                    AND valuenum > 0 AND valuenum < 400
                    THEN valuenum
                END
            ) AS sbp,
            AVG(
                CASE
                    WHEN itemid IN (220180, 220051, 225310)
                    AND valuenum > 0 AND valuenum < 300
                    THEN valuenum
                END
            ) AS dbp,
            AVG(
                CASE
                    WHEN itemid IN (220052, 220181, 225312)
                    AND valuenum > 0 AND valuenum < 300
                    THEN valuenum
                END
            ) AS mbp,
            AVG(
                CASE
                    WHEN itemid IN (220210, 224690)
                    AND valuenum > 0 AND valuenum < 70
                    THEN valuenum
                END
            ) AS resp_rate,
            AVG(
                CASE
                    WHEN itemid = 223761 AND valuenum > 70 AND valuenum < 120
                    THEN (valuenum - 32) / 1.8
                    WHEN itemid = 223762 AND valuenum > 10 AND valuenum < 50
                    THEN valuenum
                END
            ) AS temperature_c,
            AVG(
                CASE
                    WHEN itemid = 220277 AND valuenum > 0 AND valuenum <= 100
                    THEN valuenum
                END
            ) AS spo2
        FROM read_csv_auto('{chartevents_path}') AS ce
        INNER JOIN labels_df AS l
            ON ce.stay_id = l.stay_id
        WHERE
            ce.itemid IN ({itemid_list})
            AND ce.charttime > l.observation_start
            AND ce.charttime <= l.prediction_time
        GROUP BY
            l.subject_id,
            l.stay_id,
            l.prediction_time,
            ce.charttime
    )
    SELECT
        subject_id,
        stay_id,
        COUNT(*) AS vitals_chart_rows_6h,

        arg_max(heart_rate, charttime) AS heart_rate_latest_6h,
        AVG(heart_rate) AS heart_rate_mean_6h,
        MIN(heart_rate) AS heart_rate_min_6h,
        MAX(heart_rate) AS heart_rate_max_6h,
        STDDEV_SAMP(heart_rate) AS heart_rate_std_6h,
        SUM(CASE WHEN heart_rate IS NOT NULL THEN 1 ELSE 0 END) AS heart_rate_count_6h,

        arg_max(sbp, charttime) AS sbp_latest_6h,
        AVG(sbp) AS sbp_mean_6h,
        MIN(sbp) AS sbp_min_6h,
        MAX(sbp) AS sbp_max_6h,
        STDDEV_SAMP(sbp) AS sbp_std_6h,
        SUM(CASE WHEN sbp IS NOT NULL THEN 1 ELSE 0 END) AS sbp_count_6h,

        arg_max(dbp, charttime) AS dbp_latest_6h,
        AVG(dbp) AS dbp_mean_6h,
        MIN(dbp) AS dbp_min_6h,
        MAX(dbp) AS dbp_max_6h,
        STDDEV_SAMP(dbp) AS dbp_std_6h,
        SUM(CASE WHEN dbp IS NOT NULL THEN 1 ELSE 0 END) AS dbp_count_6h,

        arg_max(mbp, charttime) AS mbp_latest_6h,
        AVG(mbp) AS mbp_mean_6h,
        MIN(mbp) AS mbp_min_6h,
        MAX(mbp) AS mbp_max_6h,
        STDDEV_SAMP(mbp) AS mbp_std_6h,
        SUM(CASE WHEN mbp IS NOT NULL THEN 1 ELSE 0 END) AS mbp_count_6h,

        arg_max(resp_rate, charttime) AS resp_rate_latest_6h,
        AVG(resp_rate) AS resp_rate_mean_6h,
        MIN(resp_rate) AS resp_rate_min_6h,
        MAX(resp_rate) AS resp_rate_max_6h,
        STDDEV_SAMP(resp_rate) AS resp_rate_std_6h,
        SUM(CASE WHEN resp_rate IS NOT NULL THEN 1 ELSE 0 END) AS resp_rate_count_6h,

        arg_max(temperature_c, charttime) AS temperature_latest_6h,
        AVG(temperature_c) AS temperature_mean_6h,
        MIN(temperature_c) AS temperature_min_6h,
        MAX(temperature_c) AS temperature_max_6h,
        STDDEV_SAMP(temperature_c) AS temperature_std_6h,
        SUM(CASE WHEN temperature_c IS NOT NULL THEN 1 ELSE 0 END) AS temperature_count_6h,

        arg_max(spo2, charttime) AS spo2_latest_6h,
        AVG(spo2) AS spo2_mean_6h,
        MIN(spo2) AS spo2_min_6h,
        MAX(spo2) AS spo2_max_6h,
        STDDEV_SAMP(spo2) AS spo2_std_6h,
        SUM(CASE WHEN spo2 IS NOT NULL THEN 1 ELSE 0 END) AS spo2_count_6h
    FROM raw
    GROUP BY
        subject_id,
        stay_id
    """
    features = con.execute(query).fetchdf()
    con.unregister("labels_df")
    return features


def extract_gcs_features(
    con: duckdb.DuckDBPyConnection, labels_df: pd.DataFrame
) -> pd.DataFrame:
    """从 chartevents 提取 6 小时 GCS 特征。"""
    chartevents_path = str(MIMIC_IV_DIR / "icu" / "chartevents.csv.gz")
    con.register("labels_df", labels_df)
    itemid_list = ", ".join(str(x) for x in GCS_ITEMIDS)

    # 这里的 GCS 处理比普通生命体征更复杂：
    # 1. 先拆成 motor / verbal / eyes；
    # 2. 再用前一个时间点做简单补全；
    # 3. 最后合成 gcs_total 并做汇总统计。
    query = f"""
    WITH base AS (
        SELECT
            l.subject_id,
            l.stay_id,
            l.prediction_time,
            CAST(ce.charttime AS TIMESTAMP) AS charttime,
            MAX(CASE WHEN ce.itemid = 223901 THEN ce.valuenum END) AS gcs_motor,
            MAX(
                CASE
                    WHEN ce.itemid = 223900 AND ce.value = 'No Response-ETT' THEN 0
                    WHEN ce.itemid = 223900 THEN ce.valuenum
                END
            ) AS gcs_verbal,
            MAX(CASE WHEN ce.itemid = 220739 THEN ce.valuenum END) AS gcs_eyes,
            MAX(CASE WHEN ce.itemid = 223900 AND ce.value = 'No Response-ETT' THEN 1 ELSE 0 END) AS gcs_unable
        FROM read_csv_auto('{chartevents_path}') AS ce
        INNER JOIN labels_df AS l
            ON ce.stay_id = l.stay_id
        WHERE
            ce.itemid IN ({itemid_list})
            AND CAST(ce.charttime AS TIMESTAMP) > l.observation_start
            AND CAST(ce.charttime AS TIMESTAMP) <= l.prediction_time
        GROUP BY
            l.subject_id,
            l.stay_id,
            l.prediction_time,
            CAST(ce.charttime AS TIMESTAMP)
    ),
    lagged AS (
        SELECT
            *,
            LAG(gcs_motor) OVER w AS gcs_motor_prev,
            LAG(gcs_verbal) OVER w AS gcs_verbal_prev,
            LAG(gcs_eyes) OVER w AS gcs_eyes_prev
        FROM base
        WINDOW w AS (
            PARTITION BY subject_id, stay_id
            ORDER BY charttime
        )
    ),
    scored AS (
        SELECT
            subject_id,
            stay_id,
            charttime,
            COALESCE(gcs_motor, gcs_motor_prev) AS gcs_motor_filled,
            COALESCE(gcs_eyes, gcs_eyes_prev) AS gcs_eyes_filled,
            CASE
                WHEN gcs_verbal = 0 THEN 5
                WHEN gcs_verbal IS NULL AND gcs_verbal_prev = 0 THEN 5
                ELSE COALESCE(gcs_verbal, gcs_verbal_prev)
            END AS gcs_verbal_filled,
            gcs_unable
        FROM lagged
    ),
    final AS (
        SELECT
            subject_id,
            stay_id,
            charttime,
            gcs_motor_filled,
            gcs_verbal_filled,
            gcs_eyes_filled,
            gcs_unable,
            CASE
                WHEN gcs_motor_filled IS NULL AND gcs_verbal_filled IS NULL AND gcs_eyes_filled IS NULL
                THEN NULL
                ELSE COALESCE(gcs_motor_filled, 6) + COALESCE(gcs_verbal_filled, 5) + COALESCE(gcs_eyes_filled, 4)
            END AS gcs_total
        FROM scored
    )
    SELECT
        subject_id,
        stay_id,
        COUNT(*) AS gcs_chart_rows_6h,
        AVG(gcs_total) AS gcs_mean_6h,
        MIN(gcs_total) AS gcs_min_6h,
        MAX(gcs_total) AS gcs_max_6h,
        STDDEV_SAMP(gcs_total) AS gcs_std_6h,
        arg_max(gcs_total, charttime) AS gcs_latest_6h,
        SUM(CASE WHEN gcs_total IS NOT NULL THEN 1 ELSE 0 END) AS gcs_count_6h,
        MAX(gcs_unable) AS gcs_unable_flag_6h
    FROM final
    GROUP BY
        subject_id,
        stay_id
    """
    features = con.execute(query).fetchdf()
    con.unregister("labels_df")
    return features


def extract_lab_features(
    con: duckdb.DuckDBPyConnection, labels_df: pd.DataFrame
) -> pd.DataFrame:
    """从 labevents 提取 24 小时实验室指标特征。"""
    labevents_path = str(MIMIC_IV_DIR / "hosp" / "labevents.csv.gz")
    con.register("labels_df", labels_df)
    itemid_list = ", ".join(str(x) for x in LAB_ITEMIDS)

    # 实验室指标统一从 prediction_time 往前看 24 小时，
    # 每个指标提取 latest / min / max / mean / count。
    query = f"""
    WITH raw AS (
        SELECT
            l.subject_id,
            l.stay_id,
            l.prediction_time,
            CAST(le.charttime AS TIMESTAMP) AS charttime,
            le.itemid,
            le.valuenum
        FROM read_csv_auto('{labevents_path}') AS le
        INNER JOIN labels_df AS l
            ON le.hadm_id = l.hadm_id
        WHERE
            le.itemid IN ({itemid_list})
            AND le.valuenum IS NOT NULL
            AND CAST(le.charttime AS TIMESTAMP) > l.prediction_time - INTERVAL '24' HOUR
            AND CAST(le.charttime AS TIMESTAMP) <= l.prediction_time
    )
    SELECT
        subject_id,
        stay_id,
        COUNT(*) AS lab_event_rows_24h,

        arg_max(valuenum, charttime) FILTER (
            WHERE itemid = 50862 AND valuenum > 0 AND valuenum <= 10
        ) AS albumin_latest_24h,
        MIN(valuenum) FILTER (
            WHERE itemid = 50862 AND valuenum > 0 AND valuenum <= 10
        ) AS albumin_min_24h,
        MAX(valuenum) FILTER (
            WHERE itemid = 50862 AND valuenum > 0 AND valuenum <= 10
        ) AS albumin_max_24h,
        AVG(valuenum) FILTER (
            WHERE itemid = 50862 AND valuenum > 0 AND valuenum <= 10
        ) AS albumin_mean_24h,
        COUNT(*) FILTER (
            WHERE itemid = 50862 AND valuenum > 0 AND valuenum <= 10
        ) AS albumin_count_24h,

        arg_max(valuenum, charttime) FILTER (
            WHERE itemid = 50868 AND valuenum >= 0 AND valuenum <= 10000
        ) AS aniongap_latest_24h,
        MIN(valuenum) FILTER (
            WHERE itemid = 50868 AND valuenum >= 0 AND valuenum <= 10000
        ) AS aniongap_min_24h,
        MAX(valuenum) FILTER (
            WHERE itemid = 50868 AND valuenum >= 0 AND valuenum <= 10000
        ) AS aniongap_max_24h,
        AVG(valuenum) FILTER (
            WHERE itemid = 50868 AND valuenum >= 0 AND valuenum <= 10000
        ) AS aniongap_mean_24h,
        COUNT(*) FILTER (
            WHERE itemid = 50868 AND valuenum >= 0 AND valuenum <= 10000
        ) AS aniongap_count_24h,

        arg_max(valuenum, charttime) FILTER (
            WHERE itemid = 50882 AND valuenum > 0 AND valuenum <= 10000
        ) AS bicarbonate_latest_24h,
        MIN(valuenum) FILTER (
            WHERE itemid = 50882 AND valuenum > 0 AND valuenum <= 10000
        ) AS bicarbonate_min_24h,
        MAX(valuenum) FILTER (
            WHERE itemid = 50882 AND valuenum > 0 AND valuenum <= 10000
        ) AS bicarbonate_max_24h,
        AVG(valuenum) FILTER (
            WHERE itemid = 50882 AND valuenum > 0 AND valuenum <= 10000
        ) AS bicarbonate_mean_24h,
        COUNT(*) FILTER (
            WHERE itemid = 50882 AND valuenum > 0 AND valuenum <= 10000
        ) AS bicarbonate_count_24h,

        arg_max(valuenum, charttime) FILTER (
            WHERE itemid = 50893 AND valuenum > 0 AND valuenum <= 10000
        ) AS calcium_latest_24h,
        MIN(valuenum) FILTER (
            WHERE itemid = 50893 AND valuenum > 0 AND valuenum <= 10000
        ) AS calcium_min_24h,
        MAX(valuenum) FILTER (
            WHERE itemid = 50893 AND valuenum > 0 AND valuenum <= 10000
        ) AS calcium_max_24h,
        AVG(valuenum) FILTER (
            WHERE itemid = 50893 AND valuenum > 0 AND valuenum <= 10000
        ) AS calcium_mean_24h,
        COUNT(*) FILTER (
            WHERE itemid = 50893 AND valuenum > 0 AND valuenum <= 10000
        ) AS calcium_count_24h,

        arg_max(valuenum, charttime) FILTER (
            WHERE itemid = 50902 AND valuenum > 0 AND valuenum <= 10000
        ) AS chloride_latest_24h,
        MIN(valuenum) FILTER (
            WHERE itemid = 50902 AND valuenum > 0 AND valuenum <= 10000
        ) AS chloride_min_24h,
        MAX(valuenum) FILTER (
            WHERE itemid = 50902 AND valuenum > 0 AND valuenum <= 10000
        ) AS chloride_max_24h,
        AVG(valuenum) FILTER (
            WHERE itemid = 50902 AND valuenum > 0 AND valuenum <= 10000
        ) AS chloride_mean_24h,
        COUNT(*) FILTER (
            WHERE itemid = 50902 AND valuenum > 0 AND valuenum <= 10000
        ) AS chloride_count_24h,

        arg_max(valuenum, charttime) FILTER (
            WHERE itemid = 51301 AND valuenum > 0 AND valuenum <= 1000
        ) AS wbc_latest_24h,
        MIN(valuenum) FILTER (
            WHERE itemid = 51301 AND valuenum > 0 AND valuenum <= 1000
        ) AS wbc_min_24h,
        MAX(valuenum) FILTER (
            WHERE itemid = 51301 AND valuenum > 0 AND valuenum <= 1000
        ) AS wbc_max_24h,
        AVG(valuenum) FILTER (
            WHERE itemid = 51301 AND valuenum > 0 AND valuenum <= 1000
        ) AS wbc_mean_24h,
        COUNT(*) FILTER (
            WHERE itemid = 51301 AND valuenum > 0 AND valuenum <= 1000
        ) AS wbc_count_24h,

        arg_max(valuenum, charttime) FILTER (
            WHERE itemid = 51222 AND valuenum > 0 AND valuenum <= 30
        ) AS hemoglobin_latest_24h,
        MIN(valuenum) FILTER (
            WHERE itemid = 51222 AND valuenum > 0 AND valuenum <= 30
        ) AS hemoglobin_min_24h,
        MAX(valuenum) FILTER (
            WHERE itemid = 51222 AND valuenum > 0 AND valuenum <= 30
        ) AS hemoglobin_max_24h,
        AVG(valuenum) FILTER (
            WHERE itemid = 51222 AND valuenum > 0 AND valuenum <= 30
        ) AS hemoglobin_mean_24h,
        COUNT(*) FILTER (
            WHERE itemid = 51222 AND valuenum > 0 AND valuenum <= 30
        ) AS hemoglobin_count_24h,

        arg_max(valuenum, charttime) FILTER (
            WHERE itemid = 51265 AND valuenum > 0 AND valuenum <= 2000
        ) AS platelet_latest_24h,
        MIN(valuenum) FILTER (
            WHERE itemid = 51265 AND valuenum > 0 AND valuenum <= 2000
        ) AS platelet_min_24h,
        MAX(valuenum) FILTER (
            WHERE itemid = 51265 AND valuenum > 0 AND valuenum <= 2000
        ) AS platelet_max_24h,
        AVG(valuenum) FILTER (
            WHERE itemid = 51265 AND valuenum > 0 AND valuenum <= 2000
        ) AS platelet_mean_24h,
        COUNT(*) FILTER (
            WHERE itemid = 51265 AND valuenum > 0 AND valuenum <= 2000
        ) AS platelet_count_24h,

        arg_max(valuenum, charttime) FILTER (
            WHERE itemid = 50912 AND valuenum > 0 AND valuenum <= 150
        ) AS creatinine_latest_24h,
        MIN(valuenum) FILTER (
            WHERE itemid = 50912 AND valuenum > 0 AND valuenum <= 150
        ) AS creatinine_min_24h,
        MAX(valuenum) FILTER (
            WHERE itemid = 50912 AND valuenum > 0 AND valuenum <= 150
        ) AS creatinine_max_24h,
        AVG(valuenum) FILTER (
            WHERE itemid = 50912 AND valuenum > 0 AND valuenum <= 150
        ) AS creatinine_mean_24h,
        COUNT(*) FILTER (
            WHERE itemid = 50912 AND valuenum > 0 AND valuenum <= 150
        ) AS creatinine_count_24h,

        arg_max(valuenum, charttime) FILTER (
            WHERE itemid = 50931 AND valuenum > 0 AND valuenum <= 10000
        ) AS glucose_latest_24h,
        MIN(valuenum) FILTER (
            WHERE itemid = 50931 AND valuenum > 0 AND valuenum <= 10000
        ) AS glucose_min_24h,
        MAX(valuenum) FILTER (
            WHERE itemid = 50931 AND valuenum > 0 AND valuenum <= 10000
        ) AS glucose_max_24h,
        AVG(valuenum) FILTER (
            WHERE itemid = 50931 AND valuenum > 0 AND valuenum <= 10000
        ) AS glucose_mean_24h,
        COUNT(*) FILTER (
            WHERE itemid = 50931 AND valuenum > 0 AND valuenum <= 10000
        ) AS glucose_count_24h,

        arg_max(valuenum, charttime) FILTER (
            WHERE itemid = 51006 AND valuenum > 0 AND valuenum <= 300
        ) AS bun_latest_24h,
        MIN(valuenum) FILTER (
            WHERE itemid = 51006 AND valuenum > 0 AND valuenum <= 300
        ) AS bun_min_24h,
        MAX(valuenum) FILTER (
            WHERE itemid = 51006 AND valuenum > 0 AND valuenum <= 300
        ) AS bun_max_24h,
        AVG(valuenum) FILTER (
            WHERE itemid = 51006 AND valuenum > 0 AND valuenum <= 300
        ) AS bun_mean_24h,
        COUNT(*) FILTER (
            WHERE itemid = 51006 AND valuenum > 0 AND valuenum <= 300
        ) AS bun_count_24h,

        arg_max(valuenum, charttime) FILTER (
            WHERE itemid = 50983 AND valuenum > 0 AND valuenum <= 200
        ) AS sodium_latest_24h,
        MIN(valuenum) FILTER (
            WHERE itemid = 50983 AND valuenum > 0 AND valuenum <= 200
        ) AS sodium_min_24h,
        MAX(valuenum) FILTER (
            WHERE itemid = 50983 AND valuenum > 0 AND valuenum <= 200
        ) AS sodium_max_24h,
        AVG(valuenum) FILTER (
            WHERE itemid = 50983 AND valuenum > 0 AND valuenum <= 200
        ) AS sodium_mean_24h,
        COUNT(*) FILTER (
            WHERE itemid = 50983 AND valuenum > 0 AND valuenum <= 200
        ) AS sodium_count_24h,

        arg_max(valuenum, charttime) FILTER (
            WHERE itemid = 50971 AND valuenum > 0 AND valuenum <= 30
        ) AS potassium_latest_24h,
        MIN(valuenum) FILTER (
            WHERE itemid = 50971 AND valuenum > 0 AND valuenum <= 30
        ) AS potassium_min_24h,
        MAX(valuenum) FILTER (
            WHERE itemid = 50971 AND valuenum > 0 AND valuenum <= 30
        ) AS potassium_max_24h,
        AVG(valuenum) FILTER (
            WHERE itemid = 50971 AND valuenum > 0 AND valuenum <= 30
        ) AS potassium_mean_24h,
        COUNT(*) FILTER (
            WHERE itemid = 50971 AND valuenum > 0 AND valuenum <= 30
        ) AS potassium_count_24h,

        arg_max(valuenum, charttime) FILTER (
            WHERE itemid = 50885 AND valuenum > 0 AND valuenum <= 150
        ) AS bilirubin_total_latest_24h,
        MIN(valuenum) FILTER (
            WHERE itemid = 50885 AND valuenum > 0 AND valuenum <= 150
        ) AS bilirubin_total_min_24h,
        MAX(valuenum) FILTER (
            WHERE itemid = 50885 AND valuenum > 0 AND valuenum <= 150
        ) AS bilirubin_total_max_24h,
        AVG(valuenum) FILTER (
            WHERE itemid = 50885 AND valuenum > 0 AND valuenum <= 150
        ) AS bilirubin_total_mean_24h,
        COUNT(*) FILTER (
            WHERE itemid = 50885 AND valuenum > 0 AND valuenum <= 150
        ) AS bilirubin_total_count_24h,

        arg_max(valuenum, charttime) FILTER (
            WHERE itemid = 50813 AND valuenum > 0 AND valuenum <= 30
        ) AS lactate_latest_24h,
        MIN(valuenum) FILTER (
            WHERE itemid = 50813 AND valuenum > 0 AND valuenum <= 30
        ) AS lactate_min_24h,
        MAX(valuenum) FILTER (
            WHERE itemid = 50813 AND valuenum > 0 AND valuenum <= 30
        ) AS lactate_max_24h,
        AVG(valuenum) FILTER (
            WHERE itemid = 50813 AND valuenum > 0 AND valuenum <= 30
        ) AS lactate_mean_24h,
        COUNT(*) FILTER (
            WHERE itemid = 50813 AND valuenum > 0 AND valuenum <= 30
        ) AS lactate_count_24h,

        arg_max(valuenum, charttime) FILTER (
            WHERE itemid = 50820 AND valuenum BETWEEN 6.5 AND 8.0
        ) AS ph_latest_24h,
        MIN(valuenum) FILTER (
            WHERE itemid = 50820 AND valuenum BETWEEN 6.5 AND 8.0
        ) AS ph_min_24h,
        MAX(valuenum) FILTER (
            WHERE itemid = 50820 AND valuenum BETWEEN 6.5 AND 8.0
        ) AS ph_max_24h,
        AVG(valuenum) FILTER (
            WHERE itemid = 50820 AND valuenum BETWEEN 6.5 AND 8.0
        ) AS ph_mean_24h,
        COUNT(*) FILTER (
            WHERE itemid = 50820 AND valuenum BETWEEN 6.5 AND 8.0
        ) AS ph_count_24h
    FROM raw
    GROUP BY
        subject_id,
        stay_id
    """
    features = con.execute(query).fetchdf()
    con.unregister("labels_df")
    return features


def extract_urine_features(
    con: duckdb.DuckDBPyConnection, labels_df: pd.DataFrame
) -> pd.DataFrame:
    """从 outputevents 提取尿量特征。"""
    outputevents_path = str(MIMIC_IV_DIR / "icu" / "outputevents.csv.gz")
    con.register("labels_df", labels_df)
    itemid_list = ", ".join(str(x) for x in URINE_OUTPUT_ITEMIDS)

    # 同时统计 prediction_time 前 6 小时和前 24 小时的尿量。
    query = f"""
    WITH raw AS (
        SELECT
            l.subject_id,
            l.stay_id,
            l.prediction_time,
            CAST(oe.charttime AS TIMESTAMP) AS charttime,
            CASE
                WHEN oe.itemid = 227488 AND TRY_CAST(oe.value AS DOUBLE) > 0
                THEN -1 * TRY_CAST(oe.value AS DOUBLE)
                ELSE TRY_CAST(oe.value AS DOUBLE)
            END AS urineoutput
        FROM read_csv_auto('{outputevents_path}') AS oe
        INNER JOIN labels_df AS l
            ON oe.stay_id = l.stay_id
        WHERE
            oe.itemid IN ({itemid_list})
            AND CAST(oe.charttime AS TIMESTAMP) > l.prediction_time - INTERVAL '24' HOUR
            AND CAST(oe.charttime AS TIMESTAMP) <= l.prediction_time
    )
    SELECT
        subject_id,
        stay_id,
        SUM(CASE WHEN charttime > prediction_time - INTERVAL '6' HOUR THEN urineoutput END) AS urine_output_6h,
        COUNT(*) FILTER (
            WHERE charttime > prediction_time - INTERVAL '6' HOUR AND urineoutput IS NOT NULL
        ) AS urine_count_6h,
        SUM(urineoutput) AS urine_output_24h,
        COUNT(*) FILTER (
            WHERE urineoutput IS NOT NULL
        ) AS urine_count_24h
    FROM raw
    WHERE urineoutput IS NOT NULL
    GROUP BY
        subject_id,
        stay_id,
        prediction_time
    """
    features = con.execute(query).fetchdf()
    con.unregister("labels_df")
    return features


def extract_ventilation_features(
    con: duckdb.DuckDBPyConnection, labels_df: pd.DataFrame
) -> pd.DataFrame:
    """从 chartevents 提取简化版通气支持特征。"""
    chartevents_path = str(MIMIC_IV_DIR / "icu" / "chartevents.csv.gz")
    con.register("labels_df", labels_df)
    itemid_list = ", ".join(str(x) for x in VENTILATION_ITEMIDS)

    # 先根据设备和模式映射出通气状态，
    # 再把通气状态汇总成若干 0/1 标记特征。
    query = f"""
    WITH raw AS (
        SELECT
            l.subject_id,
            l.stay_id,
            l.prediction_time,
            CAST(ce.charttime AS TIMESTAMP) AS charttime,
            MAX(CASE WHEN ce.itemid = 226732 THEN ce.value END) AS o2_delivery_device_1,
            MAX(CASE WHEN ce.itemid = 223849 THEN ce.value END) AS ventilator_mode,
            MAX(CASE WHEN ce.itemid = 229314 THEN ce.value END) AS ventilator_mode_hamilton
        FROM read_csv_auto('{chartevents_path}') AS ce
        INNER JOIN labels_df AS l
            ON ce.stay_id = l.stay_id
        WHERE
            ce.itemid IN ({itemid_list})
            AND ce.value IS NOT NULL
            AND CAST(ce.charttime AS TIMESTAMP) > l.prediction_time - INTERVAL '6' HOUR
            AND CAST(ce.charttime AS TIMESTAMP) <= l.prediction_time
        GROUP BY
            l.subject_id,
            l.stay_id,
            l.prediction_time,
            CAST(ce.charttime AS TIMESTAMP)
    ),
    status AS (
        SELECT
            *,
            CASE
                WHEN o2_delivery_device_1 IN ('Tracheostomy tube', 'Trach mask ')
                THEN 'Tracheostomy'
                WHEN o2_delivery_device_1 IN ('Endotracheal tube')
                    OR ventilator_mode IN (
                        '(S) CMV', 'APRV', 'APRV/Biphasic+ApnPress', 'APRV/Biphasic+ApnVol',
                        'APV (cmv)', 'Ambient', 'Apnea Ventilation', 'CMV', 'CMV/ASSIST',
                        'CMV/ASSIST/AutoFlow', 'CMV/AutoFlow', 'CPAP/PPS', 'CPAP/PSV',
                        'CPAP/PSV+Apn TCPL', 'CPAP/PSV+ApnPres', 'CPAP/PSV+ApnVol', 'MMV',
                        'MMV/AutoFlow', 'MMV/PSV', 'MMV/PSV/AutoFlow', 'P-CMV', 'PCV+',
                        'PCV+/PSV', 'PCV+Assist', 'PRES/AC', 'PRVC/AC', 'PRVC/SIMV',
                        'PSV/SBT', 'SIMV', 'SIMV/AutoFlow', 'SIMV/PRES', 'SIMV/PSV',
                        'SIMV/PSV/AutoFlow', 'SIMV/VOL', 'SYNCHRON MASTER', 'SYNCHRON SLAVE',
                        'VOL/AC'
                    )
                    OR ventilator_mode_hamilton IN (
                        'APRV', 'APV (cmv)', 'Ambient', '(S) CMV', 'P-CMV', 'SIMV',
                        'APV (simv)', 'P-SIMV', 'VS', 'ASV'
                    )
                THEN 'InvasiveVent'
                WHEN o2_delivery_device_1 IN ('Bipap mask ', 'CPAP mask ')
                    OR ventilator_mode_hamilton IN ('DuoPaP', 'NIV', 'NIV-ST')
                THEN 'NonInvasiveVent'
                WHEN o2_delivery_device_1 IN ('High flow nasal cannula')
                THEN 'HFNC'
                WHEN o2_delivery_device_1 IN (
                    'Non-rebreather', 'Face tent', 'Aerosol-cool', 'Venti mask ',
                    'Medium conc mask ', 'Ultrasonic neb', 'Vapomist', 'Oxymizer',
                    'High flow neb', 'Nasal cannula'
                )
                THEN 'SupplementalOxygen'
                WHEN o2_delivery_device_1 IN ('None')
                THEN 'None'
                ELSE NULL
            END AS ventilation_status
        FROM raw
    )
    SELECT
        subject_id,
        stay_id,
        COUNT(*) AS ventilation_chart_rows_6h,
        MAX(CASE WHEN ventilation_status = 'InvasiveVent' THEN 1 ELSE 0 END) AS invasive_vent_flag_6h,
        MAX(CASE WHEN ventilation_status = 'NonInvasiveVent' THEN 1 ELSE 0 END) AS noninvasive_vent_flag_6h,
        MAX(CASE WHEN ventilation_status = 'HFNC' THEN 1 ELSE 0 END) AS hfnc_flag_6h,
        MAX(CASE WHEN ventilation_status = 'Tracheostomy' THEN 1 ELSE 0 END) AS tracheostomy_flag_6h,
        MAX(
            CASE
                WHEN ventilation_status IN (
                    'InvasiveVent', 'NonInvasiveVent', 'HFNC', 'SupplementalOxygen', 'Tracheostomy'
                )
                THEN 1 ELSE 0
            END
        ) AS any_oxygen_support_flag_6h,
        arg_max(ventilation_status, charttime) AS latest_ventilation_status_6h
    FROM status
    GROUP BY
        subject_id,
        stay_id
    """
    features = con.execute(query).fetchdf()
    con.unregister("labels_df")
    return features


def prepare_charlson_tables(con: duckdb.DuckDBPyConnection) -> None:
    """为 Charlson 共病指数计算准备依赖表。

    注意：
    真正的 Charlson SQL 不在当前仓库里，
    而是从外部 sql_scripts 目录中读取 age.sql 和 charlson.sql。
    """
    admissions_path = str(MIMIC_IV_DIR / "hosp" / "admissions.csv.gz")
    patients_path = str(MIMIC_IV_DIR / "hosp" / "patients.csv.gz")
    diagnoses_path = str(MIMIC_IV_DIR / "hosp" / "diagnoses_icd.csv.gz")
    age_sql_path = BASE_DIR / "sepsisData-mimic-iv" / "sql_scripts" / "demographics" / "age.sql"
    charlson_sql_path = BASE_DIR / "sepsisData-mimic-iv" / "sql_scripts" / "comorbidity" / "charlson.sql"

    con.execute("CREATE SCHEMA IF NOT EXISTS mimiciv_hosp")
    con.execute("CREATE SCHEMA IF NOT EXISTS mimiciv_derived")
    con.execute(
        f"""
        CREATE OR REPLACE VIEW mimiciv_hosp.admissions AS
        SELECT * FROM read_csv_auto('{admissions_path}')
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW mimiciv_hosp.patients AS
        SELECT * FROM read_csv_auto('{patients_path}')
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW mimiciv_hosp.diagnoses_icd AS
        SELECT * FROM read_csv_auto('{diagnoses_path}')
        """
    )

    con.execute(age_sql_path.read_text(encoding="utf-8"))
    con.execute(charlson_sql_path.read_text(encoding="utf-8"))


def extract_comorbidity_features(
    con: duckdb.DuckDBPyConnection, labels_df: pd.DataFrame
) -> pd.DataFrame:
    """提取 Charlson 共病指数特征。"""
    prepare_charlson_tables(con)
    con.register("labels_df", labels_df)
    query = """
    SELECT
        l.subject_id,
        l.stay_id,
        c.charlson_comorbidity_index,
        CASE WHEN c.hadm_id IS NULL THEN 1 ELSE 0 END AS charlson_missing
    FROM labels_df AS l
    LEFT JOIN mimiciv_derived.charlson AS c
        ON l.hadm_id = c.hadm_id
    """
    features = con.execute(query).fetchdf()
    con.unregister("labels_df")
    return features


def add_missing_flags(df: pd.DataFrame) -> pd.DataFrame:
    """根据 count 列自动生成 missing 标记列。"""
    out = df.copy()
    count_cols = [
        c
        for c in out.columns
        if c.endswith("_count_6h") or c.endswith("_count_24h")
    ]
    for col in count_cols:
        if col.endswith("_count_6h"):
            base = col.replace("_count_6h", "")
            out[f"{base}_missing_6h"] = (out[col].fillna(0) == 0).astype(int)
        elif col.endswith("_count_24h"):
            base = col.replace("_count_24h", "")
            out[f"{base}_missing_24h"] = (out[col].fillna(0) == 0).astype(int)
    return out


def main() -> None:
    # 主流程：
    # 1. 建队列
    # 2. 建标签
    # 3. 提取各类特征
    # 4. 合并成最终 full 数据集
    # 5. 生成 summary
    for path in [DATASET_DIR, LABEL_DIR, FEATURE_DIR, METADATA_DIR]:
        path.mkdir(parents=True, exist_ok=True)

    print("Connecting DuckDB...")
    con = duckdb.connect()
    con.execute("SET threads=4")

    print("Building adult first-ICU cohort...")
    cohort_df = build_cohort(con)
    print(f"Cohort rows: {len(cohort_df):,}")

    print("Building 24h-ahead label table...")
    labels_df, label_summary = build_label_table(cohort_df)
    labels_path = LABEL_TABLE_PATH
    labels_df.to_csv(labels_path, index=False)
    print(f"Label rows: {len(labels_df):,}")

    print("Extracting 6h vitals features from chartevents...")
    vitals_df = extract_vitals_features(con, labels_df)
    vitals_path = VITALS_FEATURES_PATH
    vitals_df.to_csv(vitals_path, index=False)
    print(f"Vitals feature rows: {len(vitals_df):,}")

    print("Extracting 6h GCS features...")
    gcs_df = extract_gcs_features(con, labels_df)
    gcs_path = GCS_FEATURES_PATH
    gcs_df.to_csv(gcs_path, index=False)
    print(f"GCS feature rows: {len(gcs_df):,}")

    print("Extracting 24h lab features from labevents...")
    lab_df = extract_lab_features(con, labels_df)
    lab_path = LAB_FEATURES_PATH
    lab_df.to_csv(lab_path, index=False)
    print(f"Lab feature rows: {len(lab_df):,}")

    print("Extracting urine output features...")
    urine_df = extract_urine_features(con, labels_df)
    urine_path = URINE_FEATURES_PATH
    urine_df.to_csv(urine_path, index=False)
    print(f"Urine feature rows: {len(urine_df):,}")

    print("Extracting simplified ventilation features...")
    vent_df = extract_ventilation_features(con, labels_df)
    vent_path = VENTILATION_FEATURES_PATH
    vent_df.to_csv(vent_path, index=False)
    print(f"Ventilation feature rows: {len(vent_df):,}")

    print("Extracting Charlson comorbidity features...")
    comorbidity_df = extract_comorbidity_features(con, labels_df)
    comorbidity_path = CHARLSON_FEATURES_PATH
    comorbidity_df.to_csv(comorbidity_path, index=False)
    print(f"Charlson feature rows: {len(comorbidity_df):,}")

    print("Assembling final dataset...")
    # 所有特征表都按 subject_id + stay_id 与标签表合并。
    dataset_df = labels_df.merge(
        vitals_df, on=["subject_id", "stay_id"], how="left", validate="one_to_one"
    )
    dataset_df = dataset_df.merge(
        gcs_df, on=["subject_id", "stay_id"], how="left", validate="one_to_one"
    )
    dataset_df = dataset_df.merge(
        lab_df, on=["subject_id", "stay_id"], how="left", validate="one_to_one"
    )
    dataset_df = dataset_df.merge(
        urine_df, on=["subject_id", "stay_id"], how="left", validate="one_to_one"
    )
    dataset_df = dataset_df.merge(
        vent_df, on=["subject_id", "stay_id"], how="left", validate="one_to_one"
    )
    dataset_df = dataset_df.merge(
        comorbidity_df, on=["subject_id", "stay_id"], how="left", validate="one_to_one"
    )
    dataset_df = add_missing_flags(dataset_df)
    dataset_path = FULL_DATASET_PATH
    dataset_df.to_csv(dataset_path, index=False)

    summary = {
        **label_summary,
        "observation_window_hours": OBS_WINDOW_HOURS,
        "horizon_hours": HORIZON_HOURS,
        "final_dataset_rows": int(len(dataset_df)),
        "vitals_features_rows": int(len(vitals_df)),
        "gcs_features_rows": int(len(gcs_df)),
        "lab_features_rows": int(len(lab_df)),
        "urine_features_rows": int(len(urine_df)),
        "ventilation_features_rows": int(len(vent_df)),
        "charlson_features_rows": int(len(comorbidity_df)),
        "dataset_columns": list(dataset_df.columns),
    }
    summary_path = FULL_SUMMARY_PATH
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Done")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved label table to: {labels_path}")
    print(f"Saved vitals feature table to: {vitals_path}")
    print(f"Saved GCS feature table to: {gcs_path}")
    print(f"Saved lab feature table to: {lab_path}")
    print(f"Saved urine feature table to: {urine_path}")
    print(f"Saved ventilation feature table to: {vent_path}")
    print(f"Saved Charlson feature table to: {comorbidity_path}")
    print(f"Saved final dataset to: {dataset_path}")
    print(f"Saved summary to: {summary_path}")


# 只有直接运行当前文件时，才会执行主流程。
if __name__ == "__main__":
    main()
