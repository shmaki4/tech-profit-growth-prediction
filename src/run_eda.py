"""Воспроизводимый расчёт ключевых статистик разведочного анализа данных (Этап 2)."""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from .data_checks import DEFAULT_DATASET_PATH, NUM_COLS, TARGET, load_dataset

COUNTRY_NAMES = {"EE": "Эстония", "LV": "Латвия"}
SECTOR_NAMES = {
    "21": "Фармацевтика",
    "26": "Электроника",
    "32": "Медицинские изделия",
    "58": "Издание ПО и игр",
    "62": "Разработка ПО и ИТ-услуги",
    "63": "Данные, хостинг и порталы",
    "72": "НИОКР",
}


def run_eda(dataset_path: str | Path = DEFAULT_DATASET_PATH) -> None:
    df = load_dataset(dataset_path, validate=True)
    n_rows = len(df)
    n_companies = df["company_id"].nunique()
    print(f"Аудит целостности пройден: {n_rows:,} строк, {n_companies:,} уникальных компаний.\n")

    # 1. Баланс целевой переменной
    p0, p1 = df["net_profit_eur"], df["net_profit_next_eur"]
    up = int((p1 > p0).sum())
    down = int((p1 < p0).sum())
    same = int((p1 == p0).sum())
    print("=== 1. Баланс целевой переменной (profit_up) ===")
    print(f"  Рост прибыли (1):       {up:,} ({up / n_rows:.1%})")
    print(f"  Снижение прибыли (0):   {down:,} ({down / n_rows:.1%})")
    print(f"  Без изменений (0):      {same:,} ({same / n_rows:.1%})\n")

    # 2. Медианные характеристики
    print("=== 2. Медианные финансовые показатели ===")
    print(f"  Медианная прибыль:      {df['net_profit_eur'].median():,.0f} EUR")
    print(f"  Медианная маржа:        {df['margin'].median():.2%}")
    print(f"  Медианный штат:         {df['employees'].median():.0f} чел.\n")

    # 3. Пропуски
    print("=== 3. Пропуски в числовых признаках ===")
    missing = df[NUM_COLS].isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    for col, cnt in missing.items():
        print(f"  {col:26s}: {cnt:6,d} ({cnt / n_rows:.2%})")
    print()

    # 4. Корреляции с целевой переменной
    print("=== 4. Топ-8 корреляций Спирмена с profit_up ===")
    sp = df[NUM_COLS].apply(lambda s: s.corr(df[TARGET], method="spearman"))
    pe = df[NUM_COLS].apply(lambda s: s.corr(df[TARGET], method="pearson"))
    corr_df = pd.DataFrame({"Spearman": sp, "Pearson": pe}).reindex(
        sp.abs().sort_values(ascending=False).index
    )
    print(corr_df.head(8).to_string(float_format=lambda x: f"{x:+.3f}"))
    print()

    # 5. Эффект убыточного года
    loss_mask = df["is_loss"] == 1
    rate_loss = df.loc[loss_mask, TARGET].mean()
    rate_prof = df.loc[~loss_mask, TARGET].mean()
    improved_still_loss = (df.loc[loss_mask & (df[TARGET] == 1), "net_profit_next_eur"] < 0).mean()
    print("=== 5. Эффект убыточного года ===")
    print(f"  После прибыли >= 0:     {rate_prof:.1%} (n={int((~loss_mask).sum()):,})")
    print(f"  После убытка:           {rate_loss:.1%} (n={int(loss_mask.sum()):,})")
    print(f"  Разрыв:                 +{(rate_loss - rate_prof) * 100:.1f} п. п.")
    print(f"  Доля улучшений после убытка, оставшихся в убытке: {improved_still_loss:.1%}\n")

    # 6. Децили маржи
    print("=== 6. Частота роста прибыли по децилям маржи ===")
    deciles = pd.qcut(df["margin"], 10, labels=range(1, 11))
    m_dec = df.groupby(deciles, observed=True).agg(
        n=(TARGET, "size"),
        min_margin=("margin", "min"),
        max_margin=("margin", "max"),
        growth_rate=(TARGET, "mean"),
    )
    print(m_dec.to_string(formatters={
        "min_margin": "{:.2%}".format,
        "max_margin": "{:.2%}".format,
        "growth_rate": "{:.1%}".format,
    }))
    print()

    # 7. Страны и отрасли
    print("=== 7. Сравнение по странам ===")
    c_tbl = df.groupby(df["country_code"].map(COUNTRY_NAMES)).agg(
        rows=(TARGET, "size"),
        companies=("company_id", "nunique"),
        growth_rate=(TARGET, "mean"),
    )
    print(c_tbl.to_string(formatters={"growth_rate": "{:.1%}".format}))
    print("\n=== 8. Сравнение по отраслям (NACE) ===")
    s_tbl = (
        df.groupby(df["nace2"].map(SECTOR_NAMES))
        .agg(rows=(TARGET, "size"), companies=("company_id", "nunique"), growth_rate=(TARGET, "mean"))
        .sort_values("rows", ascending=False)
    )
    print(s_tbl.to_string(formatters={"growth_rate": "{:.1%}".format}))


def main() -> None:
    parser = argparse.ArgumentParser(description="Воспроизведение разведочного анализа данных (EDA).")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_PATH, help="Путь к profit_growth_dataset.xlsx")
    args = parser.parse_args()
    run_eda(args.data)


if __name__ == "__main__":
    main()
