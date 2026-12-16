"""Проверка предпосылок МНК: нормальность, гомоскедастичность, мультиколлинеарность."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import shapiro
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

from regression import RegressionResult


@dataclass
class Diagnostics:
    """Результаты диагностических тестов."""

    shapiro_w: float
    shapiro_p: float
    bp_lm: float
    bp_lm_p: float
    bp_f: float
    bp_f_p: float
    reset_f: float
    reset_p: float
    durbin_watson: float
    vif_table: pd.DataFrame
    max_abs_residual: float
    max_residual_name: str


def vif_table(result: RegressionResult) -> pd.DataFrame:
    """Фактор инфляции дисперсии для каждого регрессора (без свободного члена)."""
    exog = result.model.model.exog
    rows = []
    for i, name in enumerate(result.features):
        rows.append(
            {
                "Дескриптор": name,
                "VIF": variance_inflation_factor(exog, i + 1),
            }
        )
    return pd.DataFrame(rows).sort_values("VIF", ascending=False).reset_index(drop=True)


def run_diagnostics(result: RegressionResult, names: pd.Series) -> Diagnostics:
    """Считает все диагностические тесты по остаткам модели."""
    residuals = result.residuals.to_numpy(dtype=float)

    sh = shapiro(residuals)
    bp = het_breuschpagan(residuals, result.model.model.exog)
    reset = linear_reset(result.model, power=2, use_f=True)
    dw = durbin_watson(residuals)

    abs_res = np.abs(residuals)
    max_idx = int(np.nanargmax(abs_res))
    max_name = str(names.iloc[max_idx]) if max_idx < len(names) else str(max_idx + 1)

    return Diagnostics(
        shapiro_w=float(sh.statistic),
        shapiro_p=float(sh.pvalue),
        bp_lm=float(bp[0]),
        bp_lm_p=float(bp[1]),
        bp_f=float(bp[2]),
        bp_f_p=float(bp[3]),
        reset_f=float(reset.fvalue),
        reset_p=float(reset.pvalue),
        durbin_watson=float(dw),
        vif_table=vif_table(result),
        max_abs_residual=float(abs_res[max_idx]),
        max_residual_name=max_name,
    )


def normality_verdict(p: float, alpha: float = 0.05) -> str:
    if p > alpha:
        return "Нет оснований отвергать гипотезу о нормальности остатков."
    return "Нормальность остатков отвергается на уровне значимости 5%."


def homoscedasticity_verdict(p: float, alpha: float = 0.05) -> str:
    if p > alpha:
        return "Нет оснований отвергать гипотезу о постоянстве дисперсии ошибок."
    return "Обнаружены признаки гетероскедастичности."
