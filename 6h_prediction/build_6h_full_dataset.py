#!/usr/bin/env python3
"""基于 MIMIC-IV 构建 ICU 脓毒症 6 小时早期预警数据集。

与 24h 版本的核心区别：
- HORIZON = 6h（预测未来 6 小时内是否发生脓毒症）
- 正样本门槛降低：onset >= icu_intime + 12h（而非 30h）
- 实验室窗口保持 24h（化验数据稀疏，短窗口可用性差）
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


# ---- 路径配置 ----
BASE_DIR = Path(__file__).resolve().parent.parent   # 项目根目录
MIMIC_IV_DIR = BASE_DIR / "mimic原始数据" / "mimic-iv-3.1"
SEPSIS_POSITIVE_CSV = BASE_DIR / "sepsisData-mimic-iv" / "output" / "sepsis3_patients.csv"
OUTPUT_ROOT = Path(__file__).resolve().parent / "6h_data"
DATASET_DIR = OUTPUT_ROOT / "datasets"
INTERMEDIATE_DIR = OUTPUT_ROOT / "intermediate"
LABEL_DIR = INTERMEDIATE_DIR / "labels"
FEATURE_DIR = INTERMEDIATE_DIR / "features"
METADATA_DIR = OUTPUT_ROOT / "metadata"

LABEL_TABLE_PATH = LABEL_DIR / "6h_label_table.csv"
VITALS_FEATURES_PATH = FEATURE_DIR / "6h_vitals_features.csv"
GCS_FEATURES_PATH = FEATURE_DIR / "6h_gcs_features.csv"
LAB_FEATURES_PATH = FEATURE_DIR / "6h_lab_features.csv"
URINE_FEATURES_PATH = FEATURE_DIR / "6h_urine_features.csv"
VENTILATION_FEATURES_PATH = FEATURE_DIR / "6h_ventilation_features.csv"
CHARLSON_FEATURES_PATH = FEATURE_DIR / "6h_charlson_features.csv"
FULL_DATASET_PATH = DATASET_DIR / "6h_data_full.csv"
FULL_SUMMARY_PATH = METADATA_DIR / "6h_dataset_full.json"

# ---- 任务设定 ----
OBS_WINDOW_HOURS = 6       # 观察窗：prediction_time 前 6h
HORIZON_HOURS = 6           # 预测窗：prediction_time 后 6h（核心变更）
LAB_WINDOW_HOURS = 24       # 实验室仍用 24h 窗口（化验数据稀疏）
RANDOM_SEED = 42

# ---- MIMIC-IV itemid 编码 ----
CHARTEVENTS_ITEMIDS = [
    220045,                              # heart rate
    220179, 220050, 225309,              # sbp
    220180, 220051, 225310,              # dbp
    220052, 220181, 225312,              # mbp
    220210, 224690,                      # respiratory rate
    223761, 223762,                      # temperature f/c
    220277,                              # spo2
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
    226559, 226560, 226561, 226584, 226563, 226564,
    226565, 226567, 226557, 226558, 227488, 227489,
]

VENTILATION_ITEMIDS = [
    226732,  # oxygen delivery device
    223849,  # ventilator_mode
    229314,  # ventilator_mode_hamilton
]


def build_cohort(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """构建研究队列：成年首次 ICU stay，停留 >= 6h。"""
    icustays_path = str(MIMIC_IV_DIR / "icu" / "icustays.csv.gz")
    admissions_path = str(MIMIC_IV_DIR / "hosp" / "admissions.csv.gz")
    patients_path = str(MIMIC_IV_DIR / "hosp" / "patients.csv.gz")

    query = f"""
    WITH icu AS (
        SELECT
            subject_id, hadm_id, stay_id, first_careunit,
            CAST(intime AS TIMESTAMP) AS icu_intime,
            CAST(outtime AS TIMESTAMP) AS icu_outtime,
            los * 24.0 AS icu_los_hours,
            ROW_NUMBER() OVER (PARTITION BY subject_id ORDER BY CAST(intime AS TIMESTAMP)) AS rn
        FROM read_csv_auto('{icustays_path}')
    ),
    adm AS (
        SELECT subject_id, hadm_id,
            CAST(admittime AS TIMESTAMP) AS admittime,
            CAST(dischtime AS TIMESTAMP) AS dischtime,
            admission_type, race
        FROM read_csv_auto('{admissions_path}')
    ),
    pat AS (
        SELECT subject_id, gender, anchor_age
        FROM read_csv_auto('{patients_path}')
    )
    SELECT
        icu.subject_id, icu.hadm_id, icu.stay_id,
        pat.gender, pat.anchor_age,
        adm.admission_type, adm.race, icu.first_careunit,
        adm.admittime, adm.dischtime,
        icu.icu_intime, icu.icu_outtime, icu.icu_los_hours
    FROM icu
    INNER JOIN pat ON icu.subject_id = pat.subject_id
    LEFT JOIN adm ON icu.hadm_id = adm.hadm_id
    WHERE icu.rn = 1 AND pat.anchor_age >= 18 AND icu.icu_los_hours >= {OBS_WINDOW_HOURS}
    """
    return con.execute(query).fetchdf()


def collapse_race(value: object) -> str:
    text = str(value).strip().upper()
    if not text or text == "NAN": return "UNKNOWN"
    if "WHITE" in text: return "WHITE"
    if "BLACK" in text: return "BLACK"
    if "ASIAN" in text: return "ASIAN"
    if "HISPANIC" in text or "LATINO" in text: return "HISPANIC_LATINO"
    if "UNKNOWN" in text or "UNABLE" in text: return "UNKNOWN"
    return "OTHER"


def build_label_table(cohort_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """构建 6h 预测标签表。

    正样本条件（关键变更）：
        onset_time >= icu_intime + HORIZON(6h) + OBS_WINDOW(6h) = icu_intime + 12h
    比 24h 版本（需 +30h）大幅放宽，更多早期脓毒症患者可纳入。
    """
    sepsis_df = pd.read_csv(SEPSIS_POSITIVE_CSV)
    sepsis_df["suspected_infection_time"] = pd.to_datetime(sepsis_df["suspected_infection_time"], errors="coerce")
    sepsis_df["sofa_time"] = pd.to_datetime(sepsis_df["sofa_time"], errors="coerce")
    sepsis_df["onset_time"] = sepsis_df[["suspected_infection_time", "sofa_time"]].max(axis=1)
    sepsis_onset = sepsis_df[["subject_id", "stay_id", "onset_time"]].copy()

    cohort = cohort_df.copy()
    for col in ["admittime", "dischtime", "icu_intime", "icu_outtime"]:
        cohort[col] = pd.to_datetime(cohort[col], errors="coerce")

    merged = cohort.merge(sepsis_onset, on=["subject_id", "stay_id"], how="left", validate="one_to_one")
    merged["race_group"] = merged["race"].map(collapse_race)

    # 正样本：仅需 onset >= icu_intime + 12h
    min_required_hours = HORIZON_HOURS + OBS_WINDOW_HOURS  # = 12h
    merged["positive_eligible"] = (
        merged["onset_time"].notna()
        & (merged["onset_time"] >= merged["icu_intime"] + pd.Timedelta(hours=min_required_hours))
        & (merged["onset_time"] <= merged["icu_outtime"])
    )

    pos = merged.loc[merged["positive_eligible"]].copy()
    pos["label"] = 1
    pos["prediction_time"] = pos["onset_time"] - pd.Timedelta(hours=HORIZON_HOURS)
    pos["observation_start"] = pos["prediction_time"] - pd.Timedelta(hours=OBS_WINDOW_HOURS)
    pos["prediction_offset_hours"] = (pos["prediction_time"] - pos["icu_intime"]).dt.total_seconds() / 3600.0

    # 负样本
    neg_candidates = merged.loc[merged["onset_time"].isna()].copy()
    neg_candidates["max_prediction_offset_hours"] = neg_candidates["icu_los_hours"] - OBS_WINDOW_HOURS
    neg_candidates = neg_candidates[neg_candidates["max_prediction_offset_hours"] >= 0].copy()

    pos_offsets = pos["prediction_offset_hours"].to_numpy()
    rng = np.random.default_rng(RANDOM_SEED)
    sampled_neg_rows = []
    for _, row in neg_candidates.sample(frac=1.0, random_state=RANDOM_SEED).iterrows():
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
        "subject_id", "hadm_id", "stay_id", "gender", "anchor_age",
        "admission_type", "race", "race_group", "first_careunit",
        "admittime", "dischtime", "icu_intime", "icu_outtime", "icu_los_hours",
        "onset_time", "prediction_time", "observation_start",
        "prediction_offset_hours", "label",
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
        "horizon_hours": HORIZON_HOURS,
        "obs_window_hours": OBS_WINDOW_HOURS,
    }
    return labels, summary


def extract_vitals_features(con, labels_df):
    chartevents_path = str(MIMIC_IV_DIR / "icu" / "chartevents.csv.gz")
    con.register("labels_df", labels_df)
    itemid_list = ", ".join(str(x) for x in CHARTEVENTS_ITEMIDS)
    query = f"""
    WITH raw AS (
        SELECT l.subject_id, l.stay_id, l.prediction_time, ce.charttime,
            AVG(CASE WHEN itemid=220045 AND valuenum>0 AND valuenum<300 THEN valuenum END) AS heart_rate,
            AVG(CASE WHEN itemid IN (220179,220050,225309) AND valuenum>0 AND valuenum<400 THEN valuenum END) AS sbp,
            AVG(CASE WHEN itemid IN (220180,220051,225310) AND valuenum>0 AND valuenum<300 THEN valuenum END) AS dbp,
            AVG(CASE WHEN itemid IN (220052,220181,225312) AND valuenum>0 AND valuenum<300 THEN valuenum END) AS mbp,
            AVG(CASE WHEN itemid IN (220210,224690) AND valuenum>0 AND valuenum<70 THEN valuenum END) AS resp_rate,
            AVG(CASE WHEN itemid=223761 AND valuenum>70 AND valuenum<120 THEN (valuenum-32)/1.8
                     WHEN itemid=223762 AND valuenum>10 AND valuenum<50 THEN valuenum END) AS temperature_c,
            AVG(CASE WHEN itemid=220277 AND valuenum>0 AND valuenum<=100 THEN valuenum END) AS spo2
        FROM read_csv_auto('{chartevents_path}') AS ce
        INNER JOIN labels_df AS l ON ce.stay_id=l.stay_id
        WHERE ce.itemid IN ({itemid_list})
            AND ce.charttime > l.observation_start AND ce.charttime <= l.prediction_time
        GROUP BY l.subject_id, l.stay_id, l.prediction_time, ce.charttime
    )
    SELECT subject_id, stay_id,
        COUNT(*) AS vitals_chart_rows_6h,
        arg_max(heart_rate, charttime) AS heart_rate_latest_6h,
        AVG(heart_rate) AS heart_rate_mean_6h, MIN(heart_rate) AS heart_rate_min_6h,
        MAX(heart_rate) AS heart_rate_max_6h, STDDEV_SAMP(heart_rate) AS heart_rate_std_6h,
        SUM(CASE WHEN heart_rate IS NOT NULL THEN 1 ELSE 0 END) AS heart_rate_count_6h,
        arg_max(sbp, charttime) AS sbp_latest_6h,
        AVG(sbp) AS sbp_mean_6h, MIN(sbp) AS sbp_min_6h, MAX(sbp) AS sbp_max_6h,
        STDDEV_SAMP(sbp) AS sbp_std_6h,
        SUM(CASE WHEN sbp IS NOT NULL THEN 1 ELSE 0 END) AS sbp_count_6h,
        arg_max(mbp, charttime) AS mbp_latest_6h,
        AVG(mbp) AS mbp_mean_6h, MIN(mbp) AS mbp_min_6h, MAX(mbp) AS mbp_max_6h,
        STDDEV_SAMP(mbp) AS mbp_std_6h,
        SUM(CASE WHEN mbp IS NOT NULL THEN 1 ELSE 0 END) AS mbp_count_6h,
        arg_max(resp_rate, charttime) AS resp_rate_latest_6h,
        AVG(resp_rate) AS resp_rate_mean_6h, MIN(resp_rate) AS resp_rate_min_6h,
        MAX(resp_rate) AS resp_rate_max_6h, STDDEV_SAMP(resp_rate) AS resp_rate_std_6h,
        SUM(CASE WHEN resp_rate IS NOT NULL THEN 1 ELSE 0 END) AS resp_rate_count_6h,
        arg_max(temperature_c, charttime) AS temperature_latest_6h,
        AVG(temperature_c) AS temperature_mean_6h, MIN(temperature_c) AS temperature_min_6h,
        MAX(temperature_c) AS temperature_max_6h, STDDEV_SAMP(temperature_c) AS temperature_std_6h,
        SUM(CASE WHEN temperature_c IS NOT NULL THEN 1 ELSE 0 END) AS temperature_count_6h,
        arg_max(spo2, charttime) AS spo2_latest_6h,
        AVG(spo2) AS spo2_mean_6h, MIN(spo2) AS spo2_min_6h, MAX(spo2) AS spo2_max_6h,
        STDDEV_SAMP(spo2) AS spo2_std_6h,
        SUM(CASE WHEN spo2 IS NOT NULL THEN 1 ELSE 0 END) AS spo2_count_6h
    FROM raw GROUP BY subject_id, stay_id
    """
    features = con.execute(query).fetchdf()
    con.unregister("labels_df")
    return features


def extract_gcs_features(con, labels_df):
    chartevents_path = str(MIMIC_IV_DIR / "icu" / "chartevents.csv.gz")
    con.register("labels_df", labels_df)
    itemid_list = ", ".join(str(x) for x in GCS_ITEMIDS)
    query = f"""
    WITH base AS (
        SELECT l.subject_id, l.stay_id, l.prediction_time, CAST(ce.charttime AS TIMESTAMP) AS charttime,
            MAX(CASE WHEN ce.itemid=223901 THEN ce.valuenum END) AS gcs_motor,
            MAX(CASE WHEN ce.itemid=223900 AND ce.value='No Response-ETT' THEN 0
                     WHEN ce.itemid=223900 THEN ce.valuenum END) AS gcs_verbal,
            MAX(CASE WHEN ce.itemid=220739 THEN ce.valuenum END) AS gcs_eyes,
            MAX(CASE WHEN ce.itemid=223900 AND ce.value='No Response-ETT' THEN 1 ELSE 0 END) AS gcs_unable
        FROM read_csv_auto('{chartevents_path}') AS ce
        INNER JOIN labels_df AS l ON ce.stay_id=l.stay_id
        WHERE ce.itemid IN ({itemid_list})
            AND CAST(ce.charttime AS TIMESTAMP) > l.observation_start
            AND CAST(ce.charttime AS TIMESTAMP) <= l.prediction_time
        GROUP BY l.subject_id, l.stay_id, l.prediction_time, CAST(ce.charttime AS TIMESTAMP)
    ),
    lagged AS (
        SELECT *, LAG(gcs_motor) OVER w AS gcs_motor_prev,
            LAG(gcs_verbal) OVER w AS gcs_verbal_prev,
            LAG(gcs_eyes) OVER w AS gcs_eyes_prev
        FROM base
        WINDOW w AS (PARTITION BY subject_id, stay_id ORDER BY charttime)
    ),
    scored AS (
        SELECT subject_id, stay_id, charttime,
            COALESCE(gcs_motor, gcs_motor_prev) AS gcs_motor_filled,
            COALESCE(gcs_eyes, gcs_eyes_prev) AS gcs_eyes_filled,
            CASE WHEN gcs_verbal=0 THEN 5
                 WHEN gcs_verbal IS NULL AND gcs_verbal_prev=0 THEN 5
                 ELSE COALESCE(gcs_verbal, gcs_verbal_prev) END AS gcs_verbal_filled,
            gcs_unable
        FROM lagged
    ),
    final AS (
        SELECT subject_id, stay_id, charttime,
            gcs_motor_filled, gcs_verbal_filled, gcs_eyes_filled, gcs_unable,
            CASE WHEN gcs_motor_filled IS NULL AND gcs_verbal_filled IS NULL AND gcs_eyes_filled IS NULL
                THEN NULL
                ELSE COALESCE(gcs_motor_filled,6)+COALESCE(gcs_verbal_filled,5)+COALESCE(gcs_eyes_filled,4)
            END AS gcs_total
        FROM scored
    )
    SELECT subject_id, stay_id,
        COUNT(*) AS gcs_chart_rows_6h,
        AVG(gcs_total) AS gcs_mean_6h, MIN(gcs_total) AS gcs_min_6h, MAX(gcs_total) AS gcs_max_6h,
        STDDEV_SAMP(gcs_total) AS gcs_std_6h,
        arg_max(gcs_total, charttime) AS gcs_latest_6h,
        SUM(CASE WHEN gcs_total IS NOT NULL THEN 1 ELSE 0 END) AS gcs_count_6h,
        MAX(gcs_unable) AS gcs_unable_flag_6h
    FROM final GROUP BY subject_id, stay_id
    """
    features = con.execute(query).fetchdf()
    con.unregister("labels_df")
    return features


def extract_lab_features(con, labels_df):
    """提取实验室指标（24h 窗口，因化验数据稀疏）。"""
    labevents_path = str(MIMIC_IV_DIR / "hosp" / "labevents.csv.gz")
    con.register("labels_df", labels_df)
    itemid_list = ", ".join(str(x) for x in LAB_ITEMIDS)

    # 定义每个 lab 指标的 SQL 片段
    lab_metrics = {
        50862: ("albumin", (0, 10)),
        50868: ("aniongap", (0, 10000)),
        50882: ("bicarbonate", (0, 10000)),
        50893: ("calcium", (0, 10000)),
        50902: ("chloride", (0, 10000)),
        51301: ("wbc", (0, 1000)),
        51222: ("hemoglobin", (0, 30)),
        51265: ("platelet", (0, 2000)),
        50912: ("creatinine", (0, 150)),
        50931: ("glucose", (0, 10000)),
        51006: ("bun", (0, 300)),
        50983: ("sodium", (0, 200)),
        50971: ("potassium", (0, 30)),
        50885: ("bilirubin_total", (0, 150)),
        50813: ("lactate", (0, 30)),
        50820: ("ph", (6.5, 8.0)),
    }

    agg_lines = []
    for itemid, (name, (lo, hi)) in lab_metrics.items():
        filter_clause = f"itemid={itemid} AND valuenum>{lo} AND valuenum<={hi}"
        agg_lines.append(
            f"arg_max(valuenum, charttime) FILTER (WHERE {filter_clause}) AS {name}_latest_24h,"
        )
        agg_lines.append(
            f"MIN(valuenum) FILTER (WHERE {filter_clause}) AS {name}_min_24h,"
        )
        agg_lines.append(
            f"MAX(valuenum) FILTER (WHERE {filter_clause}) AS {name}_max_24h,"
        )
        agg_lines.append(
            f"AVG(valuenum) FILTER (WHERE {filter_clause}) AS {name}_mean_24h,"
        )
        agg_lines.append(
            f"COUNT(*) FILTER (WHERE {filter_clause}) AS {name}_count_24h,"
        )

    query = f"""
    WITH raw AS (
        SELECT l.subject_id, l.stay_id, l.prediction_time,
            CAST(le.charttime AS TIMESTAMP) AS charttime, le.itemid, le.valuenum
        FROM read_csv_auto('{labevents_path}') AS le
        INNER JOIN labels_df AS l ON le.hadm_id=l.hadm_id
        WHERE le.itemid IN ({itemid_list}) AND le.valuenum IS NOT NULL
            AND CAST(le.charttime AS TIMESTAMP) > l.prediction_time - INTERVAL '{LAB_WINDOW_HOURS}' HOUR
            AND CAST(le.charttime AS TIMESTAMP) <= l.prediction_time
    )
    SELECT subject_id, stay_id, COUNT(*) AS lab_event_rows_24h,
        {chr(10).join(agg_lines)}
    FROM raw GROUP BY subject_id, stay_id
    """
    features = con.execute(query).fetchdf()
    con.unregister("labels_df")
    return features


def extract_urine_features(con, labels_df):
    outputevents_path = str(MIMIC_IV_DIR / "icu" / "outputevents.csv.gz")
    con.register("labels_df", labels_df)
    itemid_list = ", ".join(str(x) for x in URINE_OUTPUT_ITEMIDS)
    query = f"""
    WITH raw AS (
        SELECT l.subject_id, l.stay_id, l.prediction_time,
            CAST(oe.charttime AS TIMESTAMP) AS charttime,
            CASE WHEN oe.itemid=227488 AND TRY_CAST(oe.value AS DOUBLE)>0
                THEN -1*TRY_CAST(oe.value AS DOUBLE)
                ELSE TRY_CAST(oe.value AS DOUBLE) END AS urineoutput
        FROM read_csv_auto('{outputevents_path}') AS oe
        INNER JOIN labels_df AS l ON oe.stay_id=l.stay_id
        WHERE oe.itemid IN ({itemid_list})
            AND CAST(oe.charttime AS TIMESTAMP) > l.prediction_time - INTERVAL '24' HOUR
            AND CAST(oe.charttime AS TIMESTAMP) <= l.prediction_time
    )
    SELECT subject_id, stay_id,
        SUM(CASE WHEN charttime > prediction_time - INTERVAL '6' HOUR THEN urineoutput END) AS urine_output_6h,
        COUNT(*) FILTER (WHERE charttime > prediction_time-INTERVAL '6' HOUR AND urineoutput IS NOT NULL) AS urine_count_6h,
        SUM(urineoutput) AS urine_output_24h,
        COUNT(*) FILTER (WHERE urineoutput IS NOT NULL) AS urine_count_24h
    FROM raw WHERE urineoutput IS NOT NULL
    GROUP BY subject_id, stay_id, prediction_time
    """
    features = con.execute(query).fetchdf()
    con.unregister("labels_df")
    return features


def extract_ventilation_features(con, labels_df):
    chartevents_path = str(MIMIC_IV_DIR / "icu" / "chartevents.csv.gz")
    con.register("labels_df", labels_df)
    itemid_list = ", ".join(str(x) for x in VENTILATION_ITEMIDS)
    query = f"""
    WITH raw AS (
        SELECT l.subject_id, l.stay_id, l.prediction_time, CAST(ce.charttime AS TIMESTAMP) AS charttime,
            MAX(CASE WHEN ce.itemid=226732 THEN ce.value END) AS o2_delivery_device_1,
            MAX(CASE WHEN ce.itemid=223849 THEN ce.value END) AS ventilator_mode,
            MAX(CASE WHEN ce.itemid=229314 THEN ce.value END) AS ventilator_mode_hamilton
        FROM read_csv_auto('{chartevents_path}') AS ce
        INNER JOIN labels_df AS l ON ce.stay_id=l.stay_id
        WHERE ce.itemid IN ({itemid_list}) AND ce.value IS NOT NULL
            AND CAST(ce.charttime AS TIMESTAMP) > l.prediction_time - INTERVAL '6' HOUR
            AND CAST(ce.charttime AS TIMESTAMP) <= l.prediction_time
        GROUP BY l.subject_id, l.stay_id, l.prediction_time, CAST(ce.charttime AS TIMESTAMP)
    ),
    status AS (
        SELECT *,
            CASE
                WHEN o2_delivery_device_1 IN ('Tracheostomy tube','Trach mask ') THEN 'Tracheostomy'
                WHEN o2_delivery_device_1 IN ('Endotracheal tube')
                    OR ventilator_mode IN ('(S) CMV','APRV','APRV/Biphasic+ApnPress','APRV/Biphasic+ApnVol',
                        'APV (cmv)','Ambient','Apnea Ventilation','CMV','CMV/ASSIST','CMV/ASSIST/AutoFlow',
                        'CMV/AutoFlow','CPAP/PPS','CPAP/PSV','CPAP/PSV+Apn TCPL','CPAP/PSV+ApnPres',
                        'CPAP/PSV+ApnVol','MMV','MMV/AutoFlow','MMV/PSV','MMV/PSV/AutoFlow','P-CMV','PCV+',
                        'PCV+/PSV','PCV+Assist','PRES/AC','PRVC/AC','PRVC/SIMV','PSV/SBT','SIMV',
                        'SIMV/AutoFlow','SIMV/PRES','SIMV/PSV','SIMV/PSV/AutoFlow','SIMV/VOL',
                        'SYNCHRON MASTER','SYNCHRON SLAVE','VOL/AC')
                    OR ventilator_mode_hamilton IN ('APRV','APV (cmv)','Ambient','(S) CMV','P-CMV','SIMV',
                        'APV (simv)','P-SIMV','VS','ASV') THEN 'InvasiveVent'
                WHEN o2_delivery_device_1 IN ('Bipap mask ','CPAP mask ')
                    OR ventilator_mode_hamilton IN ('DuoPaP','NIV','NIV-ST') THEN 'NonInvasiveVent'
                WHEN o2_delivery_device_1 IN ('High flow nasal cannula') THEN 'HFNC'
                WHEN o2_delivery_device_1 IN ('Non-rebreather','Face tent','Aerosol-cool','Venti mask ',
                    'Medium conc mask ','Ultrasonic neb','Vapomist','Oxymizer','High flow neb','Nasal cannula')
                    THEN 'SupplementalOxygen'
                WHEN o2_delivery_device_1 IN ('None') THEN 'None'
                ELSE NULL
            END AS ventilation_status
        FROM raw
    )
    SELECT subject_id, stay_id, COUNT(*) AS ventilation_chart_rows_6h,
        MAX(CASE WHEN ventilation_status='InvasiveVent' THEN 1 ELSE 0 END) AS invasive_vent_flag_6h,
        MAX(CASE WHEN ventilation_status='NonInvasiveVent' THEN 1 ELSE 0 END) AS noninvasive_vent_flag_6h,
        MAX(CASE WHEN ventilation_status='HFNC' THEN 1 ELSE 0 END) AS hfnc_flag_6h,
        MAX(CASE WHEN ventilation_status='Tracheostomy' THEN 1 ELSE 0 END) AS tracheostomy_flag_6h,
        MAX(CASE WHEN ventilation_status IN ('InvasiveVent','NonInvasiveVent','HFNC','SupplementalOxygen','Tracheostomy')
            THEN 1 ELSE 0 END) AS any_oxygen_support_flag_6h,
        arg_max(ventilation_status, charttime) AS latest_ventilation_status_6h
    FROM status GROUP BY subject_id, stay_id
    """
    features = con.execute(query).fetchdf()
    con.unregister("labels_df")
    return features


def prepare_charlson_tables(con):
    admissions_path = str(MIMIC_IV_DIR / "hosp" / "admissions.csv.gz")
    patients_path = str(MIMIC_IV_DIR / "hosp" / "patients.csv.gz")
    diagnoses_path = str(MIMIC_IV_DIR / "hosp" / "diagnoses_icd.csv.gz")
    age_sql_path = BASE_DIR / "sepsisData-mimic-iv" / "sql_scripts" / "demographics" / "age.sql"
    charlson_sql_path = BASE_DIR / "sepsisData-mimic-iv" / "sql_scripts" / "comorbidity" / "charlson.sql"

    con.execute("CREATE SCHEMA IF NOT EXISTS mimiciv_hosp")
    con.execute("CREATE SCHEMA IF NOT EXISTS mimiciv_derived")
    con.execute(f"CREATE OR REPLACE VIEW mimiciv_hosp.admissions AS SELECT * FROM read_csv_auto('{admissions_path}')")
    con.execute(f"CREATE OR REPLACE VIEW mimiciv_hosp.patients AS SELECT * FROM read_csv_auto('{patients_path}')")
    con.execute(f"CREATE OR REPLACE VIEW mimiciv_hosp.diagnoses_icd AS SELECT * FROM read_csv_auto('{diagnoses_path}')")
    con.execute(age_sql_path.read_text(encoding="utf-8"))
    con.execute(charlson_sql_path.read_text(encoding="utf-8"))


def extract_comorbidity_features(con, labels_df):
    prepare_charlson_tables(con)
    con.register("labels_df", labels_df)
    query = """
    SELECT l.subject_id, l.stay_id,
        c.charlson_comorbidity_index,
        CASE WHEN c.hadm_id IS NULL THEN 1 ELSE 0 END AS charlson_missing
    FROM labels_df AS l
    LEFT JOIN mimiciv_derived.charlson AS c ON l.hadm_id=c.hadm_id
    """
    features = con.execute(query).fetchdf()
    con.unregister("labels_df")
    return features


def add_missing_flags(df):
    out = df.copy()
    count_cols = [c for c in out.columns if c.endswith("_count_6h") or c.endswith("_count_24h")]
    for col in count_cols:
        if col.endswith("_count_6h"):
            base = col.replace("_count_6h", "")
            out[f"{base}_missing_6h"] = (out[col].fillna(0) == 0).astype(int)
        elif col.endswith("_count_24h"):
            base = col.replace("_count_24h", "")
            out[f"{base}_missing_24h"] = (out[col].fillna(0) == 0).astype(int)
    return out


def main():
    for path in [DATASET_DIR, LABEL_DIR, FEATURE_DIR, METADATA_DIR]:
        path.mkdir(parents=True, exist_ok=True)

    print("Connecting DuckDB...")
    con = duckdb.connect()
    con.execute("SET threads=4")

    print("Building adult first-ICU cohort...")
    cohort_df = build_cohort(con)
    print(f"Cohort rows: {len(cohort_df):,}")

    print("Building 6h-ahead label table...")
    labels_df, label_summary = build_label_table(cohort_df)
    labels_df.to_csv(LABEL_TABLE_PATH, index=False)
    print(f"Label rows: {len(labels_df):,} (pos={label_summary['final_positive_rows']}, neg={label_summary['final_negative_rows']})")

    print("Extracting 6h vitals...")
    vitals_df = extract_vitals_features(con, labels_df)
    vitals_df.to_csv(VITALS_FEATURES_PATH, index=False)

    print("Extracting 6h GCS...")
    gcs_df = extract_gcs_features(con, labels_df)
    gcs_df.to_csv(GCS_FEATURES_PATH, index=False)

    print("Extracting 24h lab...")
    lab_df = extract_lab_features(con, labels_df)
    lab_df.to_csv(LAB_FEATURES_PATH, index=False)

    print("Extracting urine...")
    urine_df = extract_urine_features(con, labels_df)
    urine_df.to_csv(URINE_FEATURES_PATH, index=False)

    print("Extracting ventilation...")
    vent_df = extract_ventilation_features(con, labels_df)
    vent_df.to_csv(VENTILATION_FEATURES_PATH, index=False)

    print("Extracting Charlson...")
    comorbidity_df = extract_comorbidity_features(con, labels_df)
    comorbidity_df.to_csv(CHARLSON_FEATURES_PATH, index=False)

    print("Assembling final dataset...")
    dataset_df = labels_df.merge(vitals_df, on=["subject_id", "stay_id"], how="left", validate="one_to_one")
    dataset_df = dataset_df.merge(gcs_df, on=["subject_id", "stay_id"], how="left", validate="one_to_one")
    dataset_df = dataset_df.merge(lab_df, on=["subject_id", "stay_id"], how="left", validate="one_to_one")
    dataset_df = dataset_df.merge(urine_df, on=["subject_id", "stay_id"], how="left", validate="one_to_one")
    dataset_df = dataset_df.merge(vent_df, on=["subject_id", "stay_id"], how="left", validate="one_to_one")
    dataset_df = dataset_df.merge(comorbidity_df, on=["subject_id", "stay_id"], how="left", validate="one_to_one")
    dataset_df = add_missing_flags(dataset_df)
    dataset_df.to_csv(FULL_DATASET_PATH, index=False)

    summary = {
        **label_summary,
        "observation_window_hours": OBS_WINDOW_HOURS,
        "horizon_hours": HORIZON_HOURS,
        "lab_window_hours": LAB_WINDOW_HOURS,
        "final_dataset_rows": int(len(dataset_df)),
        "dataset_columns": list(dataset_df.columns),
    }
    FULL_SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Done!")
    print(f"Total samples: {len(dataset_df):,}")
    print(f"Saved to: {FULL_DATASET_PATH}")


if __name__ == "__main__":
    main()
