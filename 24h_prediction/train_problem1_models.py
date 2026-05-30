#!/usr/bin/env python3
"""训练脓毒症早期预警模型的脚本。"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


# 输入数据路径：这里读取的是 compact 版训练数据集。
DATA_PATH = Path(__file__).resolve().parent / "24_data" / "datasets" / "24h_data_compact.csv"

# 输出目录：训练得到的模型、评估结果、图片、summary 都会保存在这里。
OUTPUT_DIR = Path(__file__).resolve().parent / "model_output_v2"

# 这些是训练过程中的一些固定参数。
RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.5
CV_FOLDS = 5
XGB_SEARCH_ITER = 20

# 是否删除所有 _missing 标记列。
# 设为 True 时：去掉 sbp_missing_6h, sodium_missing_24h 等 19 个缺失标记列，
#             缺失值完全依赖 SimpleImputer（中位数/众数）填补。
# 设为 False 时：保留缺失标记列，模型可以利用"是否缺失"这一信息。
DROP_MISSING_FLAGS = True

# 额外排除的特征列（不参与训练）。
# 这些列会在构建特征表时直接丢弃。
DROP_EXTRA_COLS = [
    "admission_type",
    "first_careunit",
    "gcs_unable_flag_6h",
]

# 目标列和不参与训练的标识列。
TARGET_COL = "label"
ID_COLS = ["subject_id", "hadm_id", "stay_id", "prediction_time"]

# 明确告诉程序哪些列是类别变量。
# 这些列后面会做缺失填补和 One-Hot 编码。
CATEGORICAL_COLS = [
    "gender",
    "admission_type",
    "first_careunit",
]


def build_feature_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """把原始表拆成特征 X 和标签 y。"""
    # 训练时不要把 ID 列和标签列喂给模型。
    features = df.drop(columns=ID_COLS + [TARGET_COL]).copy()
    target = df[TARGET_COL].astype(int).copy()

    # GCS 无法评分时（镇静/插管等），实际意识水平比记录值更低，
    # 将 gcs_latest_6h 减去 2 分作为惩罚。
    if "gcs_unable_flag_6h" in features.columns and "gcs_latest_6h" in features.columns:
        mask = features["gcs_unable_flag_6h"] == 1
        features.loc[mask, "gcs_latest_6h"] = features.loc[mask, "gcs_latest_6h"] - 2

    # 如果开启了 DROP_MISSING_FLAGS，去掉所有 _missing 列。
    # 缺失值将在后续 Pipeline 中由 SimpleImputer 统一用中位数/众数填补。
    if DROP_MISSING_FLAGS:
        missing_cols = [c for c in features.columns if "_missing" in c]
        if missing_cols:
            features = features.drop(columns=missing_cols)

    # 去掉 DROP_EXTRA_COLS 中指定的列（如 admission_type, first_careunit 等）。
    extra_drop = [c for c in DROP_EXTRA_COLS if c in features.columns]
    if extra_drop:
        features = features.drop(columns=extra_drop)

    return features, target


def build_preprocessor(
    features: pd.DataFrame, scale_numeric: bool
) -> tuple[ColumnTransformer, list[str], list[str]]:
    """构建预处理器。

    预处理器会把：
    1. 数值列做缺失值填补；
    2. 类别列做缺失值填补 + One-Hot 编码；
    3. 如果需要，还会对数值列做标准化。
    """
    categorical_cols = [c for c in CATEGORICAL_COLS if c in features.columns]
    numeric_cols = [c for c in features.columns if c not in categorical_cols]

    # 数值列默认用中位数补缺失。
    num_steps = [("imputer", SimpleImputer(strategy="median"))]

    # 线性模型通常更依赖标准化；
    # 树模型一般不需要标准化，所以这里做成可选项。
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), numeric_cols),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )
    return preprocessor, numeric_cols, categorical_cols


def build_models(features: pd.DataFrame) -> dict[str, Pipeline]:
    """构建两个基线模型：逻辑回归和随机森林。"""
    pre_lr, _, _ = build_preprocessor(features, scale_numeric=True)
    pre_tree, _, _ = build_preprocessor(features, scale_numeric=False)

    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", pre_lr),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", pre_tree),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=400,
                        max_depth=10,
                        min_samples_leaf=2,
                        random_state=RANDOM_STATE,
                        n_jobs=4,
                    ),
                ),
            ]
        ),
    }


def build_xgboost_pipeline(features: pd.DataFrame) -> Pipeline:
    """构建 XGBoost 的训练流水线。"""
    pre_tree, _, _ = build_preprocessor(features, scale_numeric=False)
    return Pipeline(
        steps=[
            ("preprocessor", pre_tree),
            (
                "model",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=4,
                    verbosity=0,
                ),
            ),
        ]
    )


def tune_xgboost(features: pd.DataFrame, target: pd.Series) -> tuple[Pipeline, dict[str, object], pd.DataFrame]:
    """用随机搜索 + 交叉验证给 XGBoost 调参。"""
    pipeline = build_xgboost_pipeline(features)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # 这里定义要搜索的超参数范围。
    param_distributions = {
        "model__n_estimators": [200, 300, 400, 500, 700],
        "model__max_depth": [3, 4, 5, 6],
        "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__min_child_weight": [1, 3, 5, 7],
        "model__gamma": [0.0, 0.1, 0.3, 0.5],
        "model__reg_lambda": [1, 3, 5, 10],
    }

    # RandomizedSearchCV 会在给定参数空间里随机抽若干组参数进行评估。
    # 这里同时看 roc_auc / pr_auc / accuracy，
    # 但最终用 roc_auc 作为“选出最佳参数”的标准。
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=XGB_SEARCH_ITER,
        scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision", "accuracy": "accuracy"},
        refit="roc_auc",
        cv=cv,
        n_jobs=1,
        verbose=1,
        random_state=RANDOM_STATE,
        return_train_score=False,
    )
    search.fit(features, target)

    cv_results = pd.DataFrame(search.cv_results_).sort_values(
        ["rank_test_roc_auc", "rank_test_pr_auc"]
    )
    best_summary = {
        "best_params": search.best_params_,
        "best_cv_roc_auc": float(search.best_score_),
    }
    if "mean_test_pr_auc" in cv_results.columns:
        best_idx = search.best_index_
        best_summary["best_cv_pr_auc"] = float(cv_results.loc[best_idx, "mean_test_pr_auc"])
        best_summary["best_cv_accuracy"] = float(cv_results.loc[best_idx, "mean_test_accuracy"])

    return search.best_estimator_, best_summary, cv_results


def evaluate(y_true: pd.Series, y_prob: np.ndarray, threshold: float) -> dict[str, float | int]:
    """根据预测概率和阈值计算评估指标。"""
    # 先把概率按阈值转成 0/1 分类结果。
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }


def get_feature_importance(
    pipeline: Pipeline, feature_names: list[str]
) -> pd.DataFrame:
    """提取模型特征重要性。"""
    preprocessor = pipeline.named_steps["preprocessor"]
    transformed_names = preprocessor.get_feature_names_out(feature_names)
    model = pipeline.named_steps["model"]

    # 树模型通常有 feature_importances_；
    # 逻辑回归这类线性模型则常用 coef_。
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.abs(model.coef_).ravel()
    else:
        raise RuntimeError("Model has no supported feature importance output.")

    return (
        pd.DataFrame({"feature": transformed_names, "importance": values})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def plot_curves(
    results: dict[str, dict[str, np.ndarray | float]],
    y_test: pd.Series,
    output_dir: Path,
) -> None:
    """绘制并保存 ROC 曲线和 PR 曲线。"""
    plt.figure(figsize=(6, 5))
    for model_name, payload in results.items():
        fpr, tpr, _ = roc_curve(y_test, payload["test_prob"])
        plt.plot(fpr, tpr, label=f"{model_name} (AUC={payload['test_metrics']['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curves.png", dpi=180)
    plt.close()

    plt.figure(figsize=(6, 5))
    for model_name, payload in results.items():
        precision, recall, _ = precision_recall_curve(y_test, payload["test_prob"])
        plt.plot(recall, precision, label=f"{model_name} (AP={payload['test_metrics']['pr_auc']:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "pr_curves.png", dpi=180)
    plt.close()


def main() -> None:
    """主训练流程。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 读取训练数据，并拆成特征和标签。
    df = pd.read_csv(DATA_PATH)
    X, y = build_feature_table(df)

    # 按 8:2 划分训练集和测试集，并保持正负样本比例一致。
    # idx_train / idx_test 用来记录原始行号，方便后面回写预测结果。
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        df.index,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # 先训练两个基线模型。
    models = build_models(X)
    results: dict[str, dict[str, object]] = {}

    for model_name, pipeline in models.items():
        pipeline.fit(X_train, y_train)

        test_prob = pipeline.predict_proba(X_test)[:, 1]
        test_metrics = evaluate(y_test, test_prob, DEFAULT_THRESHOLD)

        results[model_name] = {
            "pipeline": pipeline,
            "threshold": DEFAULT_THRESHOLD,
            "test_metrics": test_metrics,
            "test_prob": test_prob,
        }

    # 再对 XGBoost 做交叉验证调参。
    tuned_xgb_pipeline, tuned_xgb_cv_summary, tuned_xgb_cv_results = tune_xgboost(
        X_train, y_train
    )
    tuned_xgb_cv_results.to_csv(OUTPUT_DIR / "xgboost_cv_results.csv", index=False)
    (OUTPUT_DIR / "xgboost_best_params.json").write_text(
        json.dumps(tuned_xgb_cv_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    tuned_test_prob = tuned_xgb_pipeline.predict_proba(X_test)[:, 1]
    tuned_test_metrics = evaluate(y_test, tuned_test_prob, DEFAULT_THRESHOLD)
    results["xgboost_tuned_cv"] = {
        "pipeline": tuned_xgb_pipeline,
        "threshold": DEFAULT_THRESHOLD,
        "test_metrics": tuned_test_metrics,
        "test_prob": tuned_test_prob,
        "cv_summary": tuned_xgb_cv_summary,
    }

    # 当前脚本直接把调参后的 XGBoost 视为最佳模型。
    best_model_name = "xgboost_tuned_cv"
    best_payload = results[best_model_name]
    best_pipeline = best_payload["pipeline"]

    # 导出最佳模型的特征重要性。
    feature_importance = get_feature_importance(best_pipeline, X.columns.tolist())
    feature_importance.to_csv(OUTPUT_DIR / "best_model_feature_importance.csv", index=False)

    # 汇总所有模型的测试集指标，方便横向比较。
    comparison_rows = []
    for model_name, payload in results.items():
        row = {
            "model": model_name,
            **{f"test_{k}": v for k, v in payload["test_metrics"].items()},
        }
        comparison_rows.append(row)
    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        ["test_roc_auc", "test_pr_auc"], ascending=False
    )
    comparison_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    # 绘图时只需要每个模型的概率和指标。
    plot_results = {
        name: {
            "test_prob": payload["test_prob"],
            "test_metrics": payload["test_metrics"],
        }
        for name, payload in results.items()
    }
    plot_curves(plot_results, y_test, OUTPUT_DIR)

    # 保存测试集上的逐样本预测结果，便于后续排查和分析。
    test_predictions = df.loc[idx_test, ID_COLS + [TARGET_COL]].copy()
    test_predictions = test_predictions.rename(columns={TARGET_COL: "true_label"})
    test_predictions["pred_prob"] = best_payload["test_prob"]
    test_predictions["pred_label"] = (
        test_predictions["pred_prob"] >= best_payload["threshold"]
    ).astype(int)
    test_predictions.to_csv(OUTPUT_DIR / "best_model_test_predictions.csv", index=False)

    # 保存最佳模型本体，之后可以直接加载使用。
    joblib.dump(best_pipeline, OUTPUT_DIR / "best_model.joblib")

    # 保存整体训练摘要。
    summary = {
        "dataset": str(DATA_PATH),
        "n_rows": int(len(df)),
        "n_features_before_encoding": int(X.shape[1]),
        "drop_missing_flags": DROP_MISSING_FLAGS,
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "models": {
            name: {
                "test_metrics": payload["test_metrics"],
                **({"cv_summary": payload["cv_summary"]} if "cv_summary" in payload else {}),
            }
            for name, payload in results.items()
        },
        "best_model": best_model_name,
        "best_model_threshold": float(best_payload["threshold"]),
        "threshold_policy": "fixed_0.5_no_validation_set",
        "xgboost_cv": {
            "folds": CV_FOLDS,
            "search_iterations": XGB_SEARCH_ITER,
            "refit_metric": "roc_auc",
            "best_params": tuned_xgb_cv_summary["best_params"],
            "best_cv_roc_auc": tuned_xgb_cv_summary["best_cv_roc_auc"],
            "best_cv_pr_auc": tuned_xgb_cv_summary.get("best_cv_pr_auc"),
            "best_cv_accuracy": tuned_xgb_cv_summary.get("best_cv_accuracy"),
        },
    }
    (OUTPUT_DIR / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved outputs to: {OUTPUT_DIR}")


# 只有直接运行当前文件时，才会执行主训练流程。
if __name__ == "__main__":
    main()
