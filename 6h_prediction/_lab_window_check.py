"""分析如果把实验室窗口从24h缩到6h，样本会少多少"""
import duckdb
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
LABEL_PATH = BASE_DIR / "6h_data" / "intermediate" / "labels" / "6h_label_table.csv"
MIMIC_IV_DIR = BASE_DIR.parent / "mimic原始数据" / "mimic-iv-3.1"

con = duckdb.connect()
labels = pd.read_csv(LABEL_PATH)
con.register("labels", labels)

# 实验室 itemids
LAB_ITEMIDS = [
    50868, 50882, 51301, 51265, 50912, 50931, 51006, 50983, 50971
]
itemid_list = ", ".join(str(x) for x in LAB_ITEMIDS)

# 24h 窗口：已经有的数据
result24 = con.execute(f"""
    SELECT COUNT(DISTINCT l.stay_id || '_' || l.prediction_time) AS n_24h
    FROM labels l
    INNER JOIN read_csv_auto('{MIMIC_IV_DIR}/hosp/labevents.csv.gz') le
        ON le.hadm_id = l.hadm_id
    WHERE le.itemid IN ({itemid_list})
        AND CAST(le.charttime AS TIMESTAMP) > CAST(l.prediction_time AS TIMESTAMP) - INTERVAL '24' HOUR
        AND CAST(le.charttime AS TIMESTAMP) <= CAST(l.prediction_time AS TIMESTAMP)
""").fetchone()[0]

# 6h 窗口
result6 = con.execute(f"""
    SELECT COUNT(DISTINCT l.stay_id || '_' || l.prediction_time) AS n_6h
    FROM labels l
    INNER JOIN read_csv_auto('{MIMIC_IV_DIR}/hosp/labevents.csv.gz') le
        ON le.hadm_id = l.hadm_id
    WHERE le.itemid IN ({itemid_list})
        AND CAST(le.charttime AS TIMESTAMP) > CAST(l.prediction_time AS TIMESTAMP) - INTERVAL '6' HOUR
        AND CAST(le.charttime AS TIMESTAMP) <= CAST(l.prediction_time AS TIMESTAMP)
""").fetchone()[0]

# 每个样本的 lab 数量对比
per_sample = con.execute(f"""
    SELECT
        l.stay_id, l.prediction_time,
        COUNT(*) FILTER (
            WHERE CAST(le.charttime AS TIMESTAMP) > CAST(l.prediction_time AS TIMESTAMP) - INTERVAL '24' HOUR
            AND CAST(le.charttime AS TIMESTAMP) <= CAST(l.prediction_time AS TIMESTAMP)
        ) AS n_24h,
        COUNT(*) FILTER (
            WHERE CAST(le.charttime AS TIMESTAMP) > CAST(l.prediction_time AS TIMESTAMP) - INTERVAL '6' HOUR
            AND CAST(le.charttime AS TIMESTAMP) <= CAST(l.prediction_time AS TIMESTAMP)
        ) AS n_6h
    FROM labels l
    LEFT JOIN read_csv_auto('{MIMIC_IV_DIR}/hosp/labevents.csv.gz') le
        ON le.hadm_id = l.hadm_id AND le.itemid IN ({itemid_list})
    GROUP BY l.stay_id, l.prediction_time
""").fetchdf()

total = len(labels)
print(f"总样本数: {total}")
print(f"有 ≥1 条化验 (24h 窗口): {result24} ({result24/total*100:.1f}%)")
print(f"有 ≥1 条化验 (6h 窗口):  {result6} ({result6/total*100:.1f}%)")
print(f"丢失样本: {total - result6} ({(total-result6)/total*100:.1f}%)")

print(f"\n=== 每样本化验次数分布 ===")
print(f"24h 窗口: mean={per_sample['n_24h'].mean():.1f}, median={per_sample['n_24h'].median():.1f}")
print(f"6h 窗口:  mean={per_sample['n_6h'].mean():.1f}, median={per_sample['n_6h'].median():.1f}")

# 0 化验的样本
zero_6h = (per_sample['n_6h'] == 0).sum()
zero_24h = (per_sample['n_24h'] == 0).sum()
print(f"\n0条化验样本: 24h={zero_24h}, 6h={zero_6h}")

# 只有1-2条的
few_6h = ((per_sample['n_6h'] >= 1) & (per_sample['n_6h'] <= 2)).sum()
print(f"6h窗口 仅1-2条化验: {few_6h} ({few_6h/total*100:.1f}%)")

con.close()
