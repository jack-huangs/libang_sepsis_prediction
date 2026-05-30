import pandas as pd
df = pd.read_csv("c:/Users/haung/Desktop/spesis_prediction/6h_prediction/6h_data/datasets/6h_data_full.csv")
lab_cols = [c for c in df.columns if c.endswith("_count_24h") and not c.startswith("urine")]
print("实验室指标:", [c.replace("_count_24h","") for c in lab_cols])
totals = df[lab_cols].sum(axis=1)
zero = (totals==0).sum()
print(f"总样本: {len(df)}")
print(f"24h窗口下无任何化验: {zero} ({zero/len(df)*100:.1f}%)")
print(f"有化验: {len(df)-zero} ({(len(df)-zero)/len(df)*100:.1f}%)")
print(f"每样本化验次数: mean={totals.mean():.1f}, median={totals.median():.1f}")
print(f"仅1次化验: {(totals==1).sum()} ({(totals==1).sum()/len(df)*100:.1f}%)")
print(f"1-3次化验: {((totals>=1)&(totals<=3)).sum()}")
