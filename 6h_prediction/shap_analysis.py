#!/usr/bin/env python3
"""
SHAP 分析脚本 —— 用已训练的 6h 模型，解释"为什么模型这样预测"。

这个脚本做什么？
  1. 加载之前训练好的模型（best_model.joblib）
  2. 加载测试集数据
  3. 用 SHAP 计算每个特征对每个样本的"贡献值"
  4. 画两种图：
     - 全局图：所有样本的特征重要性分布（shap_summary.png / shap_bar.png）
     - 单患者图：挑 4 个典型病例，展示"这个患者为什么被预测为高风险/低风险"

怎么运行？
  python shap_analysis.py

输出在哪？
  6h_model_output/shap_analysis/  文件夹下

══════════════════════════════════════════════════════════════════
以下代码逐行加了中文注释，适合新手阅读。
══════════════════════════════════════════════════════════════════
"""

# ============================================================
# 第一部分：导入需要的库
# ============================================================

import json                     # 读写 JSON 文件
from pathlib import Path        # 处理文件路径，比字符串拼接更安全

import joblib                   # 加载/保存 sklearn 训练好的模型
import matplotlib.pyplot as plt # 画图
import numpy as np              # 数组计算
import pandas as pd             # 表格数据处理
import shap                     # SHAP 解释库（核心！）
from sklearn.model_selection import train_test_split  # 划分训练/测试集

# ============================================================
# 第零部分：中文字体配置 —— 必须在画图之前设置！
# ============================================================
# Windows 上 matplotlib 默认不支持中文，需要手动指定字体。
# 按优先级尝试：微软雅黑 > 宋体 > 黑体，都没有就用默认字体（英文）。
import matplotlib.font_manager as fm  # 字体管理器
_fonts = [f.name for f in fm.fontManager.ttflist]  # 系统已安装的所有字体

if "Microsoft YaHei" in _fonts:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 微软雅黑
elif "SimHei" in _fonts:
    plt.rcParams["font.sans-serif"] = ["SimHei"]            # 黑体
elif "SimSun" in _fonts:
    plt.rcParams["font.sans-serif"] = ["SimSun"]            # 宋体
else:
    print("⚠ 警告：未找到中文字体，图表中文可能显示为方块。")

plt.rcParams["axes.unicode_minus"] = False  # 解决负号 '-' 显示为方块的问题

# ============================================================
# 第二部分：路径配置 —— 告诉脚本去哪里找文件
# ============================================================

# BASE_DIR = 当前脚本所在的文件夹（6h_prediction/）
BASE_DIR = Path(__file__).resolve().parent

# 训练数据（compact 版，22个特征）
DATA_PATH = BASE_DIR / "6h_data" / "datasets" / "6h_data_compact.csv"

# 已训练好的模型文件
MODEL_PATH = BASE_DIR / "6h_model_output" / "best_model.joblib"

# SHAP 图输出到哪里
OUTPUT_DIR = BASE_DIR / "6h_model_output" / "shap_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)  # 如果文件夹不存在，自动创建

# ============================================================
# 第三部分：参数定义 —— 必须和训练时完全一致！
# ============================================================

RANDOM_STATE = 42           # 随机种子，保证每次结果一样
TARGET_COL = "label"        # 标签列名（1=脓毒症, 0=非脓毒症）
ID_COLS = ["subject_id", "hadm_id", "stay_id", "prediction_time"]  # 不参与训练的 ID 列

# 训练时排除的特征（必须和 train_6h_models.py 保持一致）
DROP_EXTRA_COLS = ["admission_type", "first_careunit", "gcs_unable_flag_6h"]

# 类别变量列表
CATEGORICAL_COLS = ["gender", "admission_type", "first_careunit"]

# ============================================================
# 第四部分：特征名中英文映射 —— 让图表显示中文
# ============================================================

# 每个特征对应的中文名，看不懂英文的患者也能看懂图
FEATURE_CN = {
    "anchor_age": "年龄",
    "charlson_comorbidity_index": "Charlson共病指数",
    "heart_rate_latest_6h": "心率(6h)",
    "sbp_latest_6h": "收缩压(6h)",
    "mbp_latest_6h": "平均动脉压(6h)",
    "resp_rate_latest_6h": "呼吸频率(6h)",
    "temperature_latest_6h": "体温(6h)",
    "spo2_latest_6h": "血氧(6h)",
    "gcs_latest_6h": "GCS评分(6h)",
    "aniongap_latest_24h": "阴离子间隙(24h)",
    "bicarbonate_latest_24h": "碳酸氢根(24h)",
    "wbc_latest_24h": "白细胞(24h)",
    "platelet_latest_24h": "血小板(24h)",
    "creatinine_latest_24h": "肌酐(24h)",
    "glucose_latest_24h": "血糖(24h)",
    "bun_latest_24h": "尿素氮(24h)",
    "sodium_latest_24h": "钠(24h)",
    "potassium_latest_24h": "钾(24h)",
    "urine_output_6h": "6h尿量",
    "urine_output_24h": "24h尿量",
    "invasive_vent_flag_6h": "有创通气(6h)",
}


def clean_feature_name(name: str) -> str:
    """
    把 sklearn 预处理后生成的列名（如 num__heart_rate_latest_6h）
    转成干净的中文名（如 心率(6h)）。

    参数:
        name: sklearn 生成的原始列名，例如 'num__heart_rate_latest_6h'

    返回:
        中文名，例如 '心率(6h)'
    """
    # 去掉 sklearn 加的前缀
    name = name.replace("num__", "").replace("cat__", "")

    # One-Hot 编码产生的列名如 'gender_M'，统一简化
    if name.startswith("gender_"):
        return "性别=" + name.replace("gender_", "")

    # 查字典翻译
    return FEATURE_CN.get(name, name)  # 找不到就保留原名


def build_feature_table(df: pd.DataFrame):
    """
    从原始 CSV 表格中提取特征矩阵 X 和标签 y。
    （逻辑必须和 train_6h_models.py 中的 build_feature_table 完全一致）

    参数:
        df: 从 CSV 读出来的 DataFrame，包含所有列

    返回:
        X: 特征矩阵（只有特征列）
        y: 标签（0 或 1）
    """
    # 删除 ID 列和标签列，剩下的就是特征
    features = df.drop(columns=ID_COLS + [TARGET_COL]).copy()
    target = df[TARGET_COL].astype(int).copy()

    # GCS 惩罚：如果患者无法评分（插管/镇静），GCS 减 2 分
    if "gcs_unable_flag_6h" in features.columns and "gcs_latest_6h" in features.columns:
        mask = features["gcs_unable_flag_6h"] == 1   # 找到无法评分的患者
        features.loc[mask, "gcs_latest_6h"] = features.loc[mask, "gcs_latest_6h"] - 2

    # 删除所有 _missing 标记列（如 heart_rate_missing_6h）
    missing_cols = [c for c in features.columns if "_missing" in c]
    if missing_cols:
        features = features.drop(columns=missing_cols)

    # 删除额外排除的列
    extra_drop = [c for c in DROP_EXTRA_COLS if c in features.columns]
    if extra_drop:
        features = features.drop(columns=extra_drop)

    return features, target


# ============================================================
# 第五部分：全局 SHAP 分析 —— 看所有样本的总体规律
# ============================================================

def generate_global_shap(shap_values, X_processed, feature_names_cn, output_dir):
    """
    生成全局 SHAP 图（所有测试样本的总体特征重要性）。

    这个函数画两张图：
      - shap_summary.png：每个特征对每个样本的 SHAP 贡献分布（散点图）
      - shap_bar.png：每个特征的平均 SHAP 重要性（条形图）

    参数:
        shap_values:   SHAP 解释器输出的值对象（shape = (样本数, 特征数)）
        X_processed:   预处理后的特征矩阵
        feature_names_cn: 中文特征名列表
        output_dir:    图片保存到哪个文件夹
    """
    # --------------------------------------------------
    # 图 1：SHAP 摘要图（散点版）
    # --------------------------------------------------
    # 这是最重要的全局图！每个点 = 一个样本
    # 横轴 = SHAP 值（正→推高风险，负→降低风险）
    # 颜色 = 特征值大小（红=高，蓝=低）
    # 纵轴 = 按重要性排序的特征
    print("生成 SHAP 摘要图（全局）...")
    shap.summary_plot(
        shap_values.values,              # SHAP 值矩阵
        X_processed,                     # 特征值矩阵
        feature_names=feature_names_cn,  # 用中文名
        max_display=15,                  # 只显示前 15 个重要特征
        show=False,                      # 不弹窗显示
    )
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary.png", dpi=200, bbox_inches="tight")
    plt.close()  # 关闭图形，释放内存
    print("  → 已保存: shap_summary.png")

    # --------------------------------------------------
    # 图 2：SHAP 条形图（简洁版）
    # --------------------------------------------------
    # 和上面类似，但用条形图展示每个特征的平均重要性
    print("生成 SHAP 条形图（全局）...")
    shap.summary_plot(
        shap_values.values,
        X_processed,
        feature_names=feature_names_cn,
        plot_type="bar",                 # bar = 条形图
        max_display=15,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(output_dir / "shap_bar.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("  → 已保存: shap_bar.png")


# ============================================================
# 第六部分：单个患者 SHAP 分析 —— 解释"为什么这个人被判为高风险"
# ============================================================

def generate_single_patient_shap(
    shap_values, X_test, X_processed,
    feature_names_eng, feature_names_cn,
    idx, prob, true_label, case_name, output_dir,
):
    """
    为单个患者生成 SHAP 解释图。

    画两张图：
      - shap_waterfall_{case_name}.png：瀑布图，展示每个特征如何影响预测
      - shap_top5_{case_name}.png：Top-5 贡献条形图（类临床决策界面）

    参数:
        shap_values:      SHAP 值对象
        X_test:           原始特征（未预处理），用来查患者实际值
        X_processed:      预处理后的特征矩阵
        feature_names_eng: 英文特征名列表（sklearn 格式）
        feature_names_cn:  中文特征名列表
        idx:              这个样本在测试集中的位置编号
        prob:             模型预测的脓毒症概率
        true_label:       真实标签（0 或 1）
        case_name:        病例名称（如 "TP_正确预警"）
        output_dir:       图片保存到哪个文件夹
    """
    print(f"\n病例: {case_name}")
    print(f"  预测概率 = {prob:.4f},  真实 = {'脓毒症' if true_label==1 else '非脓毒症'}")

    # --------------------------------------------------
    # 图 A：SHAP 瀑布图
    # --------------------------------------------------
    # 瀑布图展示每个特征"一步一步"把预测从基线推向最终值的过程
    # 红色 = 推高风险的贡献，蓝色 = 降低风险的贡献
    shap.waterfall_plot(
        shap_values[idx],   # 这个样本的 SHAP 值
        max_display=8,      # 最多显示 8 个特征
        show=False,
    )
    plt.tight_layout()
    plt.savefig(output_dir / f"shap_waterfall_{case_name}.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  → 已保存: shap_waterfall_{case_name}.png")

    # --------------------------------------------------
    # 图 B：Top-5 贡献图（类似老师截图）
    # --------------------------------------------------
    sv = shap_values[idx]                  # 取这个样本的 SHAP 值
    vals = np.abs(sv.values)               # 取绝对值，看"影响力"大小
    top5_idx = np.argsort(vals)[-5:][::-1] # 找出绝对值最大的 5 个特征的索引

    # 创建画布
    fig, ax = plt.subplots(figsize=(6, 2.5))

    y_pos = range(4, -1, -1)  # 5 个条的位置，从上到下
    colors = []               # 颜色：红=推高, 蓝=降低
    labels = []               # 标签：特征名 + 实际值

    for fi in top5_idx:
        fname_cn = feature_names_cn[fi]       # 中文特征名
        shap_val = sv.values[fi]              # SHAP 贡献值

        # 尝试获取患者的原始值（如 "心率(6h) = 98.0"）
        raw_col = feature_names_eng[fi].replace("num__", "").replace("cat__", "")
        if raw_col in X_test.columns:
            raw_val = X_test.iloc[idx][raw_col]
            if pd.notna(raw_val):
                label = f"{fname_cn} = {raw_val:.1f}" if isinstance(raw_val, float) else f"{fname_cn} = {raw_val}"
            else:
                label = fname_cn
        else:
            label = fname_cn

        labels.append(label)
        colors.append("#E74C3C" if shap_val > 0 else "#3498DB")  # 红正蓝负

    # 画水平条形
    bar_heights = [sv.values[fi] for fi in top5_idx]
    ax.barh(y_pos, bar_heights, color=colors, height=0.6, edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10)
    ax.axvline(x=0, color="black", linewidth=0.8)  # 零线

    # 标题
    outcome_cn = "脓毒症" if true_label == 1 else "非脓毒症"
    ax.set_xlabel("SHAP 贡献值（+ = 推高风险）", fontsize=9)
    ax.set_title(f"{case_name} | 预测概率={prob:.3f} | 真实={outcome_cn}", fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_dir / f"shap_top5_{case_name}.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  → 已保存: shap_top5_{case_name}.png")


# ============================================================
# 第七部分：主函数 —— 组装所有步骤
# ============================================================

def main():
    """
    主流程：
      1. 加载模型和数据
      2. 划分训练/测试集
      3. 预处理 + 计算 SHAP 值
      4. 调用全局分析函数
      5. 挑 4 个典型病例，逐一调用单患者分析函数
    """
    # --------------------------------------------------
    # 步骤 1：加载模型和数据
    # --------------------------------------------------
    print("加载模型和数据...")
    pipeline = joblib.load(MODEL_PATH)   # 加载训练好的 sklearn Pipeline
    df = pd.read_csv(DATA_PATH)          # 读取 CSV 数据
    X, y = build_feature_table(df)       # 提取特征 X 和标签 y

    # --------------------------------------------------
    # 步骤 2：划分训练/测试集
    # --------------------------------------------------
    _, X_test, _, y_test, _, idx_test = train_test_split(
        X, y, df.index, test_size=0.2, random_state=RANDOM_STATE, stratify=y,
    )

    # --------------------------------------------------
    # 步骤 3：预处理 + 计算 SHAP
    # --------------------------------------------------
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    X_test_processed = preprocessor.transform(X_test)  # 把原始数据变成模型能吃的格式

    feature_names_eng = preprocessor.get_feature_names_out()
    feature_names_cn = [clean_feature_name(f) for f in feature_names_eng]
    print(f"测试集大小: {X_test_processed.shape}")

    print("计算 SHAP 值...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test_processed)

    # --------------------------------------------------
    # 步骤 4：全局 SHAP 分析
    # --------------------------------------------------
    generate_global_shap(shap_values, X_test_processed, feature_names_cn, OUTPUT_DIR)

    # --------------------------------------------------
    # 步骤 5：单患者 SHAP 分析 —— 挑 4 个典型病例
    # --------------------------------------------------
    test_ids = df.loc[idx_test, ID_COLS].reset_index(drop=True)
    test_ids["pred_prob"] = pipeline.predict_proba(X_test)[:, 1]
    test_ids["true_label"] = y_test.values

    # 四种病例的筛选条件
    tp_mask = (test_ids["true_label"] == 1) & (test_ids["pred_prob"] >= 0.5)   # TP：正确预警
    tn_mask = (test_ids["true_label"] == 0) & (test_ids["pred_prob"] < 0.5)    # TN：正确排除
    fp_mask = (test_ids["true_label"] == 0) & (test_ids["pred_prob"] >= 0.5)   # FP：误报
    fn_mask = (test_ids["true_label"] == 1) & (test_ids["pred_prob"] < 0.5)    # FN：漏报

    # 选 4 个典型案例
    cases = {
        "TP_正确预警": test_ids[tp_mask]["pred_prob"].idxmax(),  # 置信度最高的 TP
        "TN_正确排除": test_ids[tn_mask]["pred_prob"].idxmin(),  # 置信度最高的 TN
        "FP_误报":     test_ids[fp_mask]["pred_prob"].idxmax(),  # 最"冤"的误报
        "FN_漏报":     test_ids[fn_mask]["pred_prob"].idxmin(),  # 最遗憾的漏报
    }

    for case_name, idx in cases.items():
        generate_single_patient_shap(
            shap_values, X_test, X_test_processed,
            feature_names_eng, feature_names_cn,
            idx,
            test_ids.loc[idx, "pred_prob"],
            int(test_ids.loc[idx, "true_label"]),
            case_name,
            OUTPUT_DIR,
        )

    # --------------------------------------------------
    # 完成
    # --------------------------------------------------
    print(f"\n✅ 所有 SHAP 图已保存到: {OUTPUT_DIR}")
    for f in sorted(OUTPUT_DIR.iterdir()):
        if f.suffix == ".png":
            print(f"     {f.name}")


if __name__ == "__main__":
    main()
