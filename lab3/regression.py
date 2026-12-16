"""МНК-регрессия: коэффициенты, остатки, метрики качества, доверительные интервалы."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass
class RegressionResult:
    """Результаты оценки модели методом наименьших квадратов."""

    model: sm.regression.linear_model.OLSResults
    x_const: pd.DataFrame
    predicted: pd.Series
    residuals: pd.Series
    s2: float
    s: float
    features: list[str]


def fit_ols(x: pd.DataFrame, y: pd.Series, features: list[str]) -> RegressionResult:
    """Строит OLS-модель y ~ features и считает базовые метрики."""
    x_const = sm.add_constant(x)
    model = sm.OLS(y, x_const).fit()

    predicted = model.predict(x_const)
    residuals = y - predicted

    s2 = float(np.sum(residuals**2) / model.df_resid)
    s = float(np.sqrt(s2))

    return RegressionResult(
        model=model,
        x_const=x_const,
        predicted=predicted,
        residuals=residuals,
        s2=s2,
        s=s,
        features=features,
    )


def coefficients_table(result: RegressionResult, alpha: float = 0.05) -> pd.DataFrame:
    """Таблица коэффициентов, стандартных ошибок, t и p."""
    table = pd.DataFrame(
        {
            "Коэффициент": result.model.params,
            "Стандартная ошибка": result.model.bse,
            "t-статистика": result.model.tvalues,
            "p-значение": result.model.pvalues,
        }
    )
    table["Значимость"] = np.where(table["p-значение"] < alpha, "Значим", "Не значим")
    return table


def confidence_intervals_table(
    result: RegressionResult, alpha: float = 0.05
) -> pd.DataFrame:
    """95%-ные доверительные интервалы (t-статистика Стьюдента)."""
    ci = result.model.conf_int(alpha=alpha)
    table = pd.DataFrame(
        {
            "Коэффициент": result.model.params,
            "Нижняя граница": ci[0],
            "Верхняя граница": ci[1],
            "p-значение": result.model.pvalues,
        }
    )
    table["Значимость"] = np.where(
        (table["Нижняя граница"] > 0) | (table["Верхняя граница"] < 0),
        "Значим",
        "Не значим",
    )
    return table


def residuals_table(
    result: RegressionResult, names: pd.Series, y: pd.Series
) -> pd.DataFrame:
    """Фактические, предсказанные значения и МНК-остатки."""
    return pd.DataFrame(
        {
            "Вещество": names.to_numpy(),
            "Фактический logP": y.to_numpy(),
            "Предсказанный logP": result.predicted.to_numpy(),
            "МНК-остаток": result.residuals.to_numpy(),
        }
    )


def standardized_coefficients(
    x: pd.DataFrame, y: pd.Series, features: list[str]
) -> pd.DataFrame:
    """Стандартизованные коэффициенты (для сравнения вклада регрессоров)."""
    x_std = (x - x.mean()) / x.std(ddof=1)
    y_std = (y - y.mean()) / y.std(ddof=1)
    model = sm.OLS(y_std, sm.add_constant(x_std)).fit()

    table = pd.DataFrame(
        {
            "Дескриптор": features,
            "Стандартизованный коэффициент": model.params[features].to_numpy(),
        }
    )
    table["Абсолютное значение"] = table["Стандартизованный коэффициент"].abs()
    return table.sort_values("Абсолютное значение", ascending=False).reset_index(
        drop=True
    )


def model_quality(result: RegressionResult) -> dict[str, float]:
    """Сводка качества модели: R², скорр. R², F, p(F)."""
    m = result.model
    return {
        "r2": float(m.rsquared),
        "r2_adj": float(m.rsquared_adj),
        "f": float(m.fvalue),
        "f_pvalue": float(m.f_pvalue),
        "s2": result.s2,
        "s": result.s,
        "df_resid": float(m.df_resid),
        "n": int(m.nobs),
        "p": int(m.df_model),
    }
