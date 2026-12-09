"""Загрузка набора данных и программный аудит целостности (Этап 1)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

TARGET = "profit_up"

CAT_COLS = ["country_code", "nace2"]
NUM_COLS = [
    "age",
    "history_years",
    "slog_revenue",
    "revenue_growth",
    "slog_profit",
    "slog_profit_prev",
    "profit_change_to_revenue",
    "margin",
    "is_loss",
    "profit_fell",
    "slog_equity",
    "equity_to_revenue",
    "employees",
    "employees_growth",
    "startup_like",
]
RAW_COLS = CAT_COLS + NUM_COLS

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "profit_growth_dataset.xlsx"


def load_dataset(path: str | Path = DEFAULT_DATASET_PATH, validate: bool = True) -> pd.DataFrame:
    """Загрузить лист «Данные» из Excel-книги и выполнить аудит целостности."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Файл датасета не найден: {file_path}")

    df = pd.read_excel(file_path, sheet_name="Данные", dtype={"nace2": "string"})
    df["year"] = df["t"] + 1

    if validate:
        validate_dataset(df)

    return df


def validate_dataset(df: pd.DataFrame) -> None:
    """Программные assert-проверки качества данных и отсутствия утечек разбиения."""
    required_key_cols = [
        "company_id",
        "t",
        "net_profit_eur",
        "net_profit_next_eur",
        TARGET,
        "split",
    ]
    missing_cols = [c for c in required_key_cols + RAW_COLS if c not in df.columns]
    assert not missing_cols, f"Отсутствуют обязательные колонки: {missing_cols}"

    # 1. Отсутствие пропусков в ключевых полях
    for col in required_key_cols:
        na_cnt = int(df[col].isna().sum())
        assert na_cnt == 0, f"Обнаружены пропуски в ключевом поле '{col}': {na_cnt}"

    # 2. Отсутствие дублирующихся пар (company_id, t)
    dup_cnt = int(df.duplicated(subset=["company_id", "t"]).sum())
    assert dup_cnt == 0, f"Обнаружены дубликаты (company_id, t): {dup_cnt}"

    # 3. 100% согласованность бинарной метки profit_up с неравенством P_{t+1} > P_t
    expected_target = (df["net_profit_next_eur"] > df["net_profit_eur"]).astype(int)
    mismatch = int((df[TARGET].astype(int) != expected_target).sum())
    assert mismatch == 0, f"Несоответствие целевой переменной profit_up: {mismatch} строк"

    # 4. Строгость временного разбиения (out-of-time split)
    years = df["t"] + 1
    assert (years[df["split"] == "train"] <= 2022).all(), "Нарушена верхняя граница train (t+1 <= 2022)"
    assert (years[df["split"] == "valid"] == 2023).all(), "Нарушена граница valid (t+1 == 2023)"
    assert (years[df["split"] == "test"] >= 2024).all(), "Нарушена нижняя граница test (t+1 >= 2024)"
