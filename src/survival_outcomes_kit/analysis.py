from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.api.types import (
    CategoricalDtype,
    is_bool_dtype,
    is_numeric_dtype,
    is_object_dtype,
)
from scipy.stats import chi2, norm
from statsmodels.duration.hazard_regression import PHReg


TRUE_FALSE_MAP = {True: 1, False: 0, "True": 1, "False": 0, 1: 1, 0: 0}


@dataclass
class CoxAudit:
    removed_constants: List[str]
    removed_rare: List[str]
    removed_separation: List[str]
    removed_correlation: List[str]



def _normalize_event(series: pd.Series) -> pd.Series:
    if is_bool_dtype(series):
        return series.astype(int)
    return series.map(TRUE_FALSE_MAP).astype(int)



def _prepare_survival_df(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    breakdown: Optional[str] = None,
    dropna_group: bool = True,
) -> pd.DataFrame:
    data = df.copy()
    data[duration_col] = pd.to_numeric(data[duration_col], errors="coerce")
    data[event_col] = _normalize_event(data[event_col])

    required = [duration_col, event_col]
    if breakdown is not None:
        required.append(breakdown)
        if dropna_group:
            data = data.dropna(subset=[breakdown])

    data = data.dropna(subset=required)
    data = data[data[duration_col] > 0].copy()

    if breakdown is not None:
        gseries = data[breakdown]
        if is_bool_dtype(gseries) or str(gseries.dtype).lower() == "boolean":
            data[breakdown] = gseries.map({True: "True", False: "False"})
        else:
            data[breakdown] = gseries.astype("string")

    return data



def kaplan_meier_curve(
    durations: Iterable[float],
    events: Iterable[int],
) -> pd.DataFrame:
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=int)

    if len(durations) == 0:
        return pd.DataFrame(
            columns=[
                "time",
                "survival_probability",
                "survival_ci_low",
                "survival_ci_high",
                "cumulative_event_probability",
                "cumulative_event_ci_low",
                "cumulative_event_ci_high",
            ]
        )

    order = np.argsort(durations)
    t = durations[order]
    e = events[order]

    uniq_times, counts = np.unique(t, return_counts=True)
    n = len(t)
    at_risk = n - np.concatenate([[0], np.cumsum(counts)[:-1]])
    events_at_t = np.array([(e[t == ut]).sum() for ut in uniq_times], dtype=float)

    survival = np.cumprod(1.0 - events_at_t / at_risk)

    denom = at_risk * (at_risk - events_at_t)
    greenwood_terms = np.divide(
        events_at_t,
        denom,
        out=np.zeros_like(events_at_t, dtype=float),
        where=denom > 0,
    )
    greenwood = np.cumsum(greenwood_terms)
    variance = (survival ** 2) * greenwood

    z_value = 1.96
    eps = 1e-9
    se = np.sqrt(np.clip(variance, 0, None))

    s_clip = np.clip(survival, eps, 1 - eps)
    loglog = np.log(-np.log(s_clip))
    se_ll = np.divide(
        se,
        survival * np.abs(np.log(s_clip)),
        out=np.zeros_like(se, dtype=float),
        where=(survival > 0) & (np.abs(np.log(s_clip)) > 0),
    )

    lower = np.exp(-np.exp(loglog + z_value * se_ll))
    upper = np.exp(-np.exp(loglog - z_value * se_ll))

    out = pd.DataFrame(
        {
            "time": uniq_times,
            "survival_probability": survival,
            "survival_ci_low": lower,
            "survival_ci_high": upper,
        }
    )
    out["cumulative_event_probability"] = 1 - out["survival_probability"]
    out["cumulative_event_ci_low"] = 1 - out["survival_ci_high"]
    out["cumulative_event_ci_high"] = 1 - out["survival_ci_low"]
    return out



def _cumulative_event_daily(
    durations: Iterable[float],
    events: Iterable[int],
) -> pd.DataFrame:
    km = kaplan_meier_curve(durations, events)
    if km.empty:
        return pd.DataFrame(columns=["day", "F"])

    max_day = int(np.nanmax(km["time"]))
    days = np.arange(1, max_day + 1, dtype=int)
    f_step = np.zeros_like(days, dtype=float)

    idx = 0
    last_f = 0.0
    event_times = km["time"].to_numpy()
    cumulative = km["cumulative_event_probability"].to_numpy()

    for i, day in enumerate(days):
        while idx < len(event_times) and event_times[idx] <= day:
            last_f = cumulative[idx]
            idx += 1
        f_step[i] = last_f

    return pd.DataFrame({"day": days, "F": f_step})



def _remaining_event_probability(f_df: pd.DataFrame) -> pd.DataFrame:
    if f_df.empty:
        return f_df.assign(remaining_event_probability=np.nan)

    max_f = f_df["F"].iloc[-1]
    denom = (1 - f_df["F"]).replace(0, np.nan)
    rem = (max_f - f_df["F"]) / denom
    return f_df.assign(remaining_event_probability=rem.clip(lower=0))



def _step_value_at_time(km_df: pd.DataFrame, time_ref: float) -> float:
    valid = km_df[km_df["time"] <= time_ref]
    if valid.empty:
        return 0.0
    return float(valid["cumulative_event_probability"].iloc[-1])



def _logrank_global(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    group_col: str,
) -> Tuple[float, int, float]:
    d = df[[duration_col, event_col, group_col]].copy()
    d[duration_col] = pd.to_numeric(d[duration_col], errors="coerce")
    d[event_col] = _normalize_event(d[event_col])
    d = d.dropna(subset=[duration_col, event_col, group_col])
    d = d[d[duration_col] > 0]

    groups = d[group_col].unique()
    if len(groups) < 2:
        return np.nan, 0, np.nan

    times = np.sort(d.loc[d[event_col] == 1, duration_col].unique())
    if len(times) == 0:
        return np.nan, len(groups) - 1, np.nan

    observed_minus_expected = np.zeros(len(groups), dtype=float)
    variance_matrix = np.zeros((len(groups), len(groups)), dtype=float)
    by_group = {g: d[d[group_col] == g] for g in groups}

    for t in times:
        n_g = np.array([(by_group[g][duration_col] >= t).sum() for g in groups], dtype=float)
        d_g = np.array(
            [((by_group[g][duration_col] == t) & (by_group[g][event_col] == 1)).sum() for g in groups],
            dtype=float,
        )

        n = n_g.sum()
        observed_events = d_g.sum()
        if n <= 1 or observed_events == 0:
            continue

        expected = observed_events * (n_g / n)
        observed_minus_expected += d_g - expected

        factor = (observed_events * (n - observed_events)) / (n ** 2 * (n - 1))
        variance_matrix += factor * (np.diag(n_g) - np.outer(n_g, n_g) / n)

    k = len(groups)
    variance_reduced = variance_matrix[: k - 1, : k - 1]
    z_reduced = observed_minus_expected[: k - 1]

    try:
        chi2_stat = float(z_reduced.T @ np.linalg.pinv(variance_reduced) @ z_reduced)
    except Exception:
        return np.nan, k - 1, np.nan

    dof = k - 1
    p_value = float(1 - chi2.cdf(chi2_stat, dof))
    return chi2_stat, dof, p_value



def km_stratified_report(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    breakdown: Optional[str] = None,
    min_n: int = 30,
    max_levels: Optional[int] = 12,
    threshold: float = 0.05,
    dropna_group: bool = True,
    order_levels: Optional[Iterable[Any]] = None,
    show_ci: bool = True,
    show_points: bool = True,
    show_remaining_prob: bool = False,
    figsize: Tuple[int, int] = (9, 6),
    event_label: str = "evento",
    time_label: str = "Tempo",
    title_prefix: str = "Kaplan-Meier",
) -> Dict[str, Any]:
    """
    Gera relatório de Kaplan-Meier geral ou estratificado.

    Quando breakdown=None, produz o gráfico geral.
    Quando breakdown é informado, produz o gráfico por grupo.
    O gráfico de probabilidade remanescente é opcional e vem desligado por padrão.
    """
    data = _prepare_survival_df(
        df=df,
        duration_col=duration_col,
        event_col=event_col,
        breakdown=breakdown,
        dropna_group=dropna_group,
    )

    if breakdown is None:
        km = kaplan_meier_curve(data[duration_col], data[event_col])

        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(km["time"], km["cumulative_event_probability"], label=f"Geral (n={len(data)})")
        if show_ci:
            ax.fill_between(
                km["time"],
                km["cumulative_event_ci_low"],
                km["cumulative_event_ci_high"],
                alpha=0.15,
            )
        ax.set_title(f"{title_prefix} geral")
        ax.set_xlabel(time_label)
        ax.set_ylabel(f"Probabilidade acumulada de {event_label}")
        ax.legend()
        plt.tight_layout()
        plt.show()

        summary = pd.DataFrame(
            {
                "group": ["__overall__"],
                "n": [len(data)],
                "events": [int(data[event_col].sum())],
                "censored": [int((data[event_col] == 0).sum())],
                "event_rate": [float(data[event_col].mean())],
            }
        )
        return {
            "summary": summary,
            "curves": {"__overall__": km},
            "logrank": None,
            "data": data,
        }

    counts = data[breakdown].value_counts(dropna=False)
    levels = counts.index.tolist()

    if order_levels is not None:
        levels = [str(x) for x in order_levels if str(x) in set(levels)]
    else:
        levels = [str(x) for x in levels]
        levels = sorted(levels, key=lambda x: counts.get(x, 0), reverse=True)

    if max_levels is not None and len(levels) > max_levels:
        levels = levels[:max_levels]
        data = data[data[breakdown].isin(levels)]

    counts2 = data[breakdown].value_counts()
    keep_levels = [lvl for lvl in levels if counts2.get(lvl, 0) >= min_n]
    data = data[data[breakdown].isin(keep_levels)].copy()

    if data[breakdown].nunique() < 2:
        raise ValueError(f"Menos de 2 grupos com n >= {min_n} para '{breakdown}'.")

    summary = (
        data.groupby(breakdown)[event_col]
        .agg(n="size", events="sum")
        .assign(
            censored=lambda x: x["n"] - x["events"],
            event_rate=lambda x: x["events"] / x["n"],
        )
        .sort_values("n", ascending=False)
        .reset_index()
    )

    chi2_stat, dof, p_value = _logrank_global(data, duration_col, event_col, breakdown)

    ncols = 2 if show_remaining_prob else 1
    fig, axes = plt.subplots(1, ncols, figsize=(14, 5) if show_remaining_prob else figsize)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    main_ax = axes[0]
    remaining_ax = axes[1] if show_remaining_prob else None

    curves: Dict[str, pd.DataFrame] = {}
    max_time_per_group: Dict[str, float] = {}

    for _, row in summary.iterrows():
        level = row[breakdown]
        sub = data[data[breakdown] == level][[duration_col, event_col]]
        km = kaplan_meier_curve(sub[duration_col], sub[event_col])
        curves[str(level)] = km
        max_time_per_group[str(level)] = float(sub[duration_col].max())

        (line,) = main_ax.plot(
            km["time"],
            km["cumulative_event_probability"],
            label=f"{level} (n={len(sub)})",
        )
        color = line.get_color()

        if show_ci:
            main_ax.fill_between(
                km["time"],
                km["cumulative_event_ci_low"],
                km["cumulative_event_ci_high"],
                alpha=0.12,
                color=color,
            )

        if show_remaining_prob and remaining_ax is not None:
            f_df = _cumulative_event_daily(sub[duration_col], sub[event_col])
            r_df = _remaining_event_probability(f_df)
            remaining_ax.plot(
                r_df["day"],
                r_df["remaining_event_probability"],
                label=f"{level} (n={len(sub)})",
                color=color,
            )
            if show_points:
                cross = r_df[r_df["remaining_event_probability"] <= threshold]
                if not cross.empty:
                    day_star = int(cross["day"].iloc[0])
                    rem_star = float(cross["remaining_event_probability"].iloc[0])
                    remaining_ax.scatter([day_star], [rem_star], s=25, color=color)
                    remaining_ax.annotate(
                        f"{level}: {day_star}d",
                        xy=(day_star, rem_star),
                        xytext=(5, 5),
                        textcoords="offset points",
                        color=color,
                    )

    time_ref = min(max_time_per_group.values())
    main_ax.axvline(time_ref, linestyle="--", linewidth=1.1, color="black", alpha=0.8)

    for i, (_, row) in enumerate(summary.iterrows()):
        level = str(row[breakdown])
        prob_ref = _step_value_at_time(curves[level], time_ref)
        if show_points:
            main_ax.scatter([time_ref], [prob_ref], s=25, zorder=3)
        main_ax.annotate(
            f"{prob_ref:.2%}",
            xy=(time_ref, prob_ref),
            xytext=(6, 6 + i * 10),
            textcoords="offset points",
            fontsize=10,
        )

    main_ax.set_title(f"{title_prefix} por {breakdown}")
    main_ax.set_xlabel(time_label)
    main_ax.set_ylabel(f"Probabilidade acumulada de {event_label}")
    main_ax.legend()

    if show_remaining_prob and remaining_ax is not None:
        remaining_ax.axhline(
            threshold,
            linestyle="--",
            linewidth=1,
            color="gray",
            alpha=0.85,
            label=f"{int(threshold * 100)}% ref.",
        )
        remaining_ax.set_title(f"Probabilidade remanescente por {breakdown}")
        remaining_ax.set_xlabel(time_label)
        remaining_ax.set_ylabel(f"Probabilidade futura de {event_label} | sem evento até t")
        remaining_ax.legend()

    plt.tight_layout()
    plt.show()

    return {
        "summary": summary,
        "curves": curves,
        "logrank": {
            "chi2": chi2_stat,
            "degrees_of_freedom": dof,
            "p_value": p_value,
            "significant_5pct": bool(np.isfinite(p_value) and p_value < 0.05),
        },
        "data": data,
    }



def fit_cox_impact_model(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    min_cell: int = 5,
    corr_thresh: float = 0.95,
    ties: str = "efron",
    round_duration_up: bool = True,
    event_positive_label: str = "evento ocorre antes",
    event_negative_label: str = "evento ocorre depois",
) -> Dict[str, Any]:
    data = _prepare_survival_df(df, duration_col, event_col)

    predictor_cols = [c for c in data.columns if c not in [duration_col, event_col]]
    bool_cols = [c for c in predictor_cols if is_bool_dtype(data[c])]
    categorical_cols = [
        c for c in predictor_cols if is_object_dtype(data[c]) or isinstance(data[c].dtype, CategoricalDtype)
    ]
    numeric_cols = [c for c in predictor_cols if is_numeric_dtype(data[c]) and c != duration_col]

    for col in bool_cols:
        data[col] = data[col].astype(int)

    dummies = (
        pd.get_dummies(data[categorical_cols], drop_first=True, dtype=int)
        if categorical_cols
        else pd.DataFrame(index=data.index)
    )
    x = pd.concat([data[numeric_cols], data[bool_cols], dummies], axis=1)

    removed_constants: List[str] = []
    removed_rare: List[str] = []
    removed_correlation: List[str] = []
    removed_separation: List[str] = []

    x = x.replace([np.inf, -np.inf], np.nan)
    x.columns = x.columns.astype(str)
    x = x.loc[:, ~x.columns.duplicated(keep="first")]
    x = x.dropna(axis=1, how="all")

    for col in list(x.columns):
        if pd.Series(x[col]).nunique(dropna=True) <= 1:
            removed_constants.append(col)
            x = x.drop(columns=[col])

    num_in_x = [c for c in x.columns if c in numeric_cols]
    if num_in_x:
        x[num_in_x] = (x[num_in_x] - x[num_in_x].mean()) / x[num_in_x].std(ddof=0)
        x[num_in_x] = x[num_in_x].fillna(0)

    model_df = pd.concat([data[[duration_col, event_col]], x], axis=1).dropna()
    y = model_df[event_col].astype(int)

    keep_cols: List[str] = []
    for col in x.columns:
        current = model_df[col]
        unique_vals = set(current.dropna().unique())
        if unique_vals.issubset({0, 1}):
            tab = pd.crosstab(y, current)
            if tab.shape == (2, 2) and (tab.values >= min_cell).all():
                keep_cols.append(col)
            else:
                removed_rare.append(col)
        else:
            keep_cols.append(col)

    x = model_df[keep_cols]

    for col in list(x.columns):
        current = model_df[col]
        if set(current.unique()).issubset({0, 1}):
            tab = pd.crosstab(model_df[event_col], current)
            if tab.shape != (2, 2) or (tab == 0).any().any():
                removed_separation.append(col)
                x = x.drop(columns=[col])

    if x.shape[1] > 1:
        corr = x.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = [col for col in upper.columns if (upper[col] > corr_thresh).any()]
        if to_drop:
            removed_correlation.extend(to_drop)
            x = x.drop(columns=to_drop)

    model_df = pd.concat([model_df[[duration_col, event_col]], x], axis=1).dropna()
    if round_duration_up:
        model_df[duration_col] = np.ceil(model_df[duration_col]).astype(int)

    model_df = model_df.sort_values(duration_col)
    endog = model_df[duration_col].astype(float).values
    status = model_df[event_col].astype(int).values
    exog = model_df[x.columns].astype(float).to_numpy()

    if exog.shape[1] == 0:
        raise ValueError("Nenhuma variável elegível restou após a limpeza para ajustar o modelo de Cox.")

    model = PHReg(endog=endog, exog=exog, status=status, ties=ties)
    result = model.fit()

    exog_names = list(x.columns)
    params = pd.Series(result.params, index=exog_names, name="coefficient")
    bse = pd.Series(result.bse, index=exog_names, name="standard_error")

    z_score = params / bse
    pvals = 2 * (1 - norm.cdf(np.abs(z_score)))

    with np.errstate(over="ignore", invalid="ignore"):
        hazard_ratio = np.exp(params.to_numpy())
        hr_low = np.exp((params - 1.96 * bse).to_numpy())
        hr_high = np.exp((params + 1.96 * bse).to_numpy())

    impact_table = (
        pd.DataFrame(
            {
                "variable": exog_names,
                "hazard_ratio": hazard_ratio,
                "hr_ci_low_95": hr_low,
                "hr_ci_high_95": hr_high,
                "coefficient": params.to_numpy(),
                "standard_error": bse.to_numpy(),
                "z_score": z_score.to_numpy(),
                "p_value": np.asarray(pvals),
            }
        )
        .assign(
            impact_abs=lambda d: np.abs(d["coefficient"]),
            direction=lambda d: np.where(
                d["hazard_ratio"].isna(),
                "undefined",
                np.where(d["hazard_ratio"] > 1, event_positive_label, event_negative_label),
            ),
        )
        .sort_values("impact_abs", ascending=False)
        .reset_index(drop=True)
    )

    audit = CoxAudit(
        removed_constants=removed_constants,
        removed_rare=removed_rare,
        removed_separation=removed_separation,
        removed_correlation=removed_correlation,
    )

    diagnostics = {
        "rows": int(len(model_df)),
        "events": int(model_df[event_col].sum()),
        "censored": int((model_df[event_col] == 0).sum()),
        "variables": int(x.shape[1]),
        "epv": float(model_df[event_col].sum() / max(1, x.shape[1])),
    }

    return {
        "model": model,
        "result": result,
        "impact_table": impact_table,
        "model_df": model_df,
        "feature_columns": exog_names,
        "audit": audit,
        "diagnostics": diagnostics,
    }



def variables_impact_table(*args: Any, **kwargs: Any) -> pd.DataFrame:
    return fit_cox_impact_model(*args, **kwargs)["impact_table"]



def horizon_by_segment_report(
    df: pd.DataFrame,
    duration_col: str,
    event_col: str,
    min_horizon: int,
) -> pd.DataFrame:
    data = _prepare_survival_df(df, duration_col, event_col)

    cat_cols = [
        c
        for c in data.columns
        if (
            is_bool_dtype(data[c])
            or is_object_dtype(data[c])
            or isinstance(data[c].dtype, CategoricalDtype)
        )
        and c not in [event_col]
    ]

    frames = []
    for col in cat_cols:
        tmp = (
            data.groupby(col)
            .agg(
                n=(duration_col, "size"),
                events=(event_col, "sum"),
                max_duration=(duration_col, "max"),
                p95_duration=(duration_col, lambda x: x.quantile(0.95)),
                mean_duration=(duration_col, "mean"),
            )
            .reset_index()
        )
        tmp.insert(0, "variable", col)
        tmp.rename(columns={col: "level"}, inplace=True)
        frames.append(tmp)

    if not frames:
        return pd.DataFrame(
            columns=["variable", "level", "n", "events", "max_duration", "p95_duration", "mean_duration"]
        )

    report = pd.concat(frames, ignore_index=True)
    report = report[report["max_duration"] < min_horizon]
    report = report.sort_values(["max_duration", "variable"]).reset_index(drop=True)
    return report
