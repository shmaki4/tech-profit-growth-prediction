"""Воспроизводимое обучение моделей, эксперименты A–D, Permutation Importance и разбор ошибок (Этап 3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_checks import CAT_COLS, DEFAULT_DATASET_PATH, NUM_COLS, RAW_COLS, TARGET, load_dataset
from .features import EXTRA_COLS, FE_COLS, build_historical_features

warnings.filterwarnings("ignore")


def evaluate(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    prob = np.clip(prob, 1e-6, 1 - 1e-6)
    pred = (prob >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred)),
        "recall": float(recall_score(y_true, pred)),
        "log_loss": float(log_loss(y_true, prob)),
    }


def prep_hgb(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for c in CAT_COLS:
        out[c] = out[c].astype("category")
    return out


def fit_regularized_hgb(
    df_fe: pd.DataFrame,
    train_mask: pd.Series,
    cols: list[str],
) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        categorical_features="from_dtype",
        learning_rate=0.03,
        max_iter=500,
        max_leaf_nodes=25,
        min_samples_leaf=80,
        l2_regularization=5.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        random_state=42,
    )
    model.fit(
        prep_hgb(df_fe.loc[train_mask, cols]),
        df_fe.loc[train_mask, TARGET].to_numpy(),
    )
    return model


def run_modeling(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    save_metrics: Path | None = None,
) -> dict:
    df = load_dataset(dataset_path, validate=True)

    tr = df["split"] == "train"
    va = df["split"] == "valid"
    te = df["split"] == "test"
    y_tr = df.loc[tr, TARGET].to_numpy()
    y_va = df.loc[va, TARGET].to_numpy()
    y_te = df.loc[te, TARGET].to_numpy()

    X_tr = df.loc[tr, RAW_COLS].copy()
    X_va = df.loc[va, RAW_COLS].copy()
    X_te = df.loc[te, RAW_COLS].copy()

    # === Часть 1: Базовые модели на 17 исходных признаках ===
    p_loss = df.loc[tr & (df["is_loss"] == 1), TARGET].mean()
    p_prof = df.loc[tr & (df["is_loss"] == 0), TARGET].mean()

    preds_va = {"baseline_is_loss": np.where(X_va["is_loss"] == 1, p_loss, p_prof)}
    preds_te = {"baseline_is_loss": np.where(X_te["is_loss"] == 1, p_loss, p_prof)}

    prep_lr = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])
    prep_rf = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])

    m_lr = Pipeline([("prep", prep_lr), ("clf", LogisticRegression(C=0.5, max_iter=500))])
    m_lr.fit(X_tr, y_tr)
    preds_va["logistic_regression"] = m_lr.predict_proba(X_va)[:, 1]
    preds_te["logistic_regression"] = m_lr.predict_proba(X_te)[:, 1]

    m_rf = Pipeline([
        ("prep", prep_rf),
        ("clf", RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=20, n_jobs=-1, random_state=42)),
    ])
    m_rf.fit(X_tr, y_tr)
    preds_va["random_forest"] = m_rf.predict_proba(X_va)[:, 1]
    preds_te["random_forest"] = m_rf.predict_proba(X_te)[:, 1]

    m_hgb = HistGradientBoostingClassifier(
        categorical_features="from_dtype",
        learning_rate=0.04,
        max_iter=400,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        l2_regularization=2.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        random_state=42,
    )
    m_hgb.fit(prep_hgb(X_tr), y_tr)
    preds_va["hist_gradient_boosting"] = m_hgb.predict_proba(prep_hgb(X_va))[:, 1]
    preds_te["hist_gradient_boosting"] = m_hgb.predict_proba(prep_hgb(X_te))[:, 1]

    benchmarks = {}
    print("=== 1. Сравнение базовых моделей (17 признаков) ===")
    for name in preds_te:
        v = evaluate(y_va, preds_va[name])
        t = evaluate(y_te, preds_te[name])
        benchmarks[name] = {"valid_roc_auc": v["roc_auc"], **t}
        print(
            f"  {name:24s} | Valid AUC: {v['roc_auc']:.4f} | Test AUC: {t['roc_auc']:.4f} | "
            f"Acc: {t['accuracy']:.1%} | F1: {t['f1']:.3f} | LogLoss: {t['log_loss']:.4f}"
        )

    # === Часть 2: 5 новых признаков и эксперименты A–D ===
    df_fe = build_historical_features(df)
    m_base = fit_regularized_hgb(df_fe, tr, RAW_COLS)
    m_plus5 = fit_regularized_hgb(df_fe, tr, FE_COLS)
    m_recent = fit_regularized_hgb(df_fe, tr & (df_fe["t"] >= 2019), FE_COLS)
    m_final = fit_regularized_hgb(df_fe, tr | va, FE_COLS)

    experiments = {}
    print("\n=== 2. Контролируемые эксперименты A–D (регуляризованный HGB) ===")
    for key, mdl, cols, has_val in [
        ("A_raw_17", m_base, RAW_COLS, True),
        ("B_plus5_fe", m_plus5, FE_COLS, True),
        ("C_plus5_since_2019", m_recent, FE_COLS, True),
        ("D_final_train_plus_valid", m_final, FE_COLS, False),
    ]:
        va_auc = (
            float(roc_auc_score(y_va, mdl.predict_proba(prep_hgb(df_fe.loc[va, cols]))[:, 1]))
            if has_val
            else None
        )
        te_ev = evaluate(y_te, mdl.predict_proba(prep_hgb(df_fe.loc[te, cols]))[:, 1])
        experiments[key] = {"valid_roc_auc": va_auc, **te_ev}
        va_str = f"{va_auc:.4f}" if va_auc is not None else "  —   "
        print(
            f"  {key:26s} | Valid AUC: {va_str} | Test AUC: {te_ev['roc_auc']:.4f} | "
            f"Acc: {te_ev['accuracy']:.1%} | F1: {te_ev['f1']:.3f} | LogLoss: {te_ev['log_loss']:.4f}"
        )

    # === Часть 3: Permutation Importance (valid, модель B) ===
    pi = permutation_importance(
        m_plus5,
        prep_hgb(df_fe.loc[va, FE_COLS]),
        y_va,
        scoring="roc_auc",
        n_repeats=5,
        random_state=42,
        n_jobs=1,
    )
    imp_df = (
        pd.DataFrame({
            "feature": FE_COLS,
            "is_engineered": [c in EXTRA_COLS for c in FE_COLS],
            "roc_auc_drop": pi.importances_mean,
        })
        .sort_values("roc_auc_drop", ascending=False)
        .head(10)
    )
    print("\n=== 3. Топ-10 признаков (Permutation Importance, valid) ===")
    for rank, row in enumerate(imp_df.itertuples(index=False), start=1):
        tag = "[новый]" if row.is_engineered else "[базовый]"
        print(f"  {rank:2d}. {row.feature:24s} {tag:10s} drop={row.roc_auc_drop:.4f}")

    # === Часть 4: Матрица ошибок, децильный лифт и сегментный анализ (модель D) ===
    p_final_te = m_final.predict_proba(prep_hgb(df_fe.loc[te, FE_COLS]))[:, 1]
    cm = confusion_matrix(y_te, (p_final_te >= 0.5).astype(int))
    tn, fp, fn, tp = (int(x) for x in cm.ravel())

    df_te = df.loc[te].copy().reset_index(drop=True)
    df_te["pred"] = p_final_te
    df_te["correct"] = ((df_te["pred"] >= 0.5).astype(int) == df_te[TARGET]).astype(int)
    df_te["abs_delta"] = (df_te["net_profit_next_eur"] - df_te["net_profit_eur"]).abs()
    df_te["decile"] = pd.qcut(df_te["pred"], 10, labels=False) + 1
    lift = df_te.groupby("decile")[TARGET].mean()

    high_conf = (df_te["pred"] - 0.5).abs() > 0.25
    high_conf_share = float(high_conf.mean())
    high_conf_acc = float(df_te.loc[high_conf, "correct"].mean())

    print("\n=== 4. Финальная модель D: диагностика на тесте (2024–2026) ===")
    print(f"  Confusion Matrix: TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}")
    print(f"  Децильный лифт:   1-й дециль = {lift.loc[1]:.1%}  -->  10-й дециль = {lift.loc[10]:.1%}")
    print(f"  Уверенные прогнозы (|p - 0.5| > 0.25): доля {high_conf_share:.1%}, точность {high_conf_acc:.1%}")

    def seg_table(series: pd.Series, group_name: str) -> list[dict]:
        rows = []
        for val, sub in df_te.groupby(series, observed=True):
            yg, pg = sub[TARGET].to_numpy(), sub["pred"].to_numpy()
            rows.append({
                "group": group_name,
                "segment": str(val),
                "rows": int(len(sub)),
                "growth_rate": float(yg.mean()),
                "roc_auc": float(roc_auc_score(yg, pg)),
                "accuracy": float(accuracy_score(yg, (pg >= 0.5).astype(int))),
            })
        return rows

    segments = (
        seg_table(df_te["is_loss"].map({0: "Прибыль >= 0", 1: "Убыток (is_loss = 1)"}), "Текущий год")
        + seg_table(df_te["country_code"].map({"EE": "Эстония (EE)", "LV": "Латвия (LV)"}), "Страна")
        + seg_table(df_te["startup_like"].map({0: "Обычные компании", 1: "Стартап-профиль"}), "Тип бизнеса")
        + seg_table(
            pd.cut(
                df_te["abs_delta"],
                [-1, 5000, 25000, 1e12],
                labels=["Мелкий сдвиг (<= 5 тыс. EUR)", "Средний (5-25 тыс. EUR)", "Крупный (> 25 тыс. EUR)"],
            ),
            "Размер сдвига |Delta|",
        )
    )
    print("\n=== 5. Сегментный анализ на тесте ===")
    for s in segments:
        print(
            f"  [{s['group']:21s}] {s['segment']:28s} | n={s['rows']:6,d} | "
            f"Факт: {s['growth_rate']:.1%} | AUC: {s['roc_auc']:.3f} | Acc: {s['accuracy']:.1%}"
        )

    results = {
        "benchmarks": benchmarks,
        "experiments": experiments,
        "permutation_importance_top10": imp_df.to_dict(orient="records"),
        "final_test_diagnostics": {
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "decile_lift": {str(k): float(v) for k, v in lift.items()},
            "high_confidence_share": high_conf_share,
            "high_confidence_accuracy": high_conf_acc,
        },
        "segments": segments,
    }

    if save_metrics is not None:
        save_metrics.parent.mkdir(parents=True, exist_ok=True)
        save_metrics.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nМетрики сохранены в {save_metrics}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Воспроизведение обучения и оценки моделей ML.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_PATH, help="Путь к profit_growth_dataset.xlsx")
    parser.add_argument("--save-metrics", type=Path, default=None, help="Опциональный путь для сохранения JSON-метрик")
    args = parser.parse_args()
    run_modeling(args.data, args.save_metrics)


if __name__ == "__main__":
    main()
