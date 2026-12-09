"""Конструирование строго исторических признаков без утечек из будущего (t' <= t)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data_checks import RAW_COLS

EXTRA_COLS = [
    "slog_profit_diff",
    "slog_equity_diff",
    "margin_vs_hist",
    "loss_rate_hist",
    "roe_proxy",
]
FE_COLS = RAW_COLS + EXTRA_COLS


def signed_log(x: pd.Series | np.ndarray) -> np.ndarray:
    """Знаковый логарифм: sign(x) * ln(1 + |x|)."""
    return np.sign(x) * np.log1p(np.abs(x))


def inv_signed_log(z: pd.Series | np.ndarray) -> np.ndarray:
    """Обратное преобразование к знаковому логарифму: sign(z) * (exp(|z|) - 1)."""
    return np.sign(z) * np.expm1(np.abs(z))


def build_historical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавить 5 предметных признаков строго по хронологической истории каждой компании.

    Соответствует Листингу А.1 проектного отчёта:
    - slog_profit_diff: годовое изменение знакового логарифма прибыли
    - slog_equity_diff: годовое изменение знакового логарифма капитала (только при t - t_prev == 1)
    - margin_vs_hist: отклонение маржи от собственной средней исторической маржи (tau < t)
    - loss_rate_hist: накопленная доля прошлых убыточных лет компании (tau < t)
    - roe_proxy: робастная оценка ROE с защитой знаменателя (+1 000 EUR) и винзоризацией [-5, 5]
    """
    df_fe = df.sort_values(["company_id", "t"]).copy()
    g = df_fe.groupby("company_id", sort=False)
    is_next_yr = g["t"].diff().eq(1)

    df_fe["slog_profit_diff"] = df_fe["slog_profit"] - df_fe["slog_profit_prev"]
    df_fe["slog_equity_diff"] = df_fe["slog_equity"] - g["slog_equity"].shift(1).where(is_next_yr)
    df_fe["margin_vs_hist"] = df_fe["margin"] - g["margin"].transform(
        lambda s: s.expanding().mean().shift(1)
    )
    df_fe["loss_rate_hist"] = g["is_loss"].transform(
        lambda s: s.expanding().mean().shift(1)
    )

    prof_eur = inv_signed_log(df_fe["slog_profit"])
    eq_eur = inv_signed_log(df_fe["slog_equity"])
    df_fe["roe_proxy"] = np.clip(prof_eur / (np.abs(eq_eur) + 1000.0), -5.0, 5.0)

    return df_fe.loc[df.index]
