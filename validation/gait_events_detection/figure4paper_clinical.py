"""
pd_clinical_mixed_analysis.py

PD-only clinical performance analysis for a single model and a single trial subset.

This script:
- loads per-trial gait-event metrics and laterality metrics
- merges them into one per-trial table
- extracts subject ID, timepoint, and task from the trial filename
- keeps only:
    * one algorithm (default: TCN)
    * one event type (default: IC)
    * one timepoint (default: F3)
    * one task (default: SI, i.e. Single Intermittent)
- attaches selected clinical variables from the metadata Excel file
- generates two mixed-layout figures (2 x 3):
    1) F1 score figure
    2) left-right accuracy figure

Layout of each figure:
- first row: continuous clinical variables shown as scatter plots
  with linear regression line and Spearman correlation in the title
- second row: discrete clinical variables shown as boxplots
  with non-parametric statistical testing

Continuous variables:
- UPDRS III
- MoCA
- LEDD

Discrete variables:
- FOG
- Phenotype
- H&Y stage

Statistical testing for discrete variables:
- 2 levels  -> Mann-Whitney U
- 3+ levels -> Kruskal-Wallis omnibus + pairwise Mann-Whitney U with Bonferroni correction

Author:
- generated for your workflow
"""

from __future__ import annotations

import re
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


# ============================================================
# PATHS / USER CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

METADATA_XLSX = ROOT / "data" / "ICICLE Gait - 20250414_Paolo.xlsx"
BASE_DIR = Path(__file__).resolve().parents[0] / "results" / "_analysis_plots"

GAIT_CSV = BASE_DIR / "per_trial_metrics_ss_optimized.csv"
LATERALITY_CSV = BASE_DIR / "per_trial_laterality.csv"

OUTPUT_DIR = Path(__file__).resolve().parents[0] / "results" / "_pd_clinical_mixed_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALGORITHM_TO_ANALYZE = "TCN"
EVENT_TYPE_TO_ANALYZE = "IC"
TIMEPOINT_FILTER = "F3"
TASK_FILTER = "SI"  # SI = Single Intermittent

ALPHA = 0.001
MIN_SAMPLES_PER_LEVEL = 2
MIN_POINTS_FOR_SCATTER = 3
DROP_UNKNOWN_LEVELS = True


# ============================================================
# GRAPHICS
# ============================================================

GRAPHICS = {
    "figure_size": (15, 9),
    "figure_dpi": 300,
    "suptitle_fontsize": 18,
    "subplot_title_fontsize": 11,
    "axis_label_fontsize": 16,
    "tick_label_fontsize": 13,
    "annotation_fontsize": 10,
    "n_annotation_fontsize": 10,
    "grid_alpha": 0.20,
    "grid_linestyle": "--",
    "axis_spine_linewidth": 1.0,
    "point_size": 34,
    "point_alpha": 0.50,
    "line_width": 2.0,
    "box_width": 0.55,
    "show_fliers": False,
    "median_linewidth": 2.0,
    "box_alpha": 0.75,
    "box_linewidth": 1.2,
    "whisker_linewidth": 1.1,
    "cap_linewidth": 1.1,
    "title_pad": 8,
    "wspace": 0.45,
    "hspace": 0.38,
    "x_tick_rotation": 20,
    "median_text_bbox_alpha": 0.75,
}

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

POINT_COLOR = "#8EC5E8"
# POINT_COLOR = "#6BAED6"
# POINT_COLOR = "#A6CEE3"

REGRESSION_LINE_COLOR = "#000000"
# REGRESSION_LINE_COLOR = "#222222"
# REGRESSION_LINE_COLOR = "#2F4B7C"

GRID_COLOR = "#D0D0D0"
TITLE_COLOR = "#111111"

DISCRETE_BOX_COLORS = ["#000080", "#3A5FCD", "#63B8FF"]
# DISCRETE_BOX_COLORS = ["#1f618d", "#2e86c1", "#85c1e9"]


# ============================================================
# CLINICAL VARIABLE CONFIGURATION
# ============================================================

CONTINUOUS_FACTORS = [
    {"name": "UPDRS III", "raw_col": "updrs_iii", "xlabel": "UPDRS III"},
    {"name": "MoCA", "raw_col": "moca", "xlabel": "MoCA"},
    {"name": "LEDD", "raw_col": "ledd", "xlabel": "LEDD"},
]

DISCRETE_FACTORS = [
    {"name": "FOG", "group_col": "fog_group"},
    {"name": "Phenotype", "group_col": "phenotype_group"},
    {"name": "H&Y stage", "group_col": "hy_group"},
]

NUMERIC_BIN_CONFIG = {
    "updrs_iii": {
        "bins": [-np.inf, 32, 58, np.inf],
        "labels": ["Low", "Moderate", "Severe"],
    },
    "hy": {
        "bins": [-np.inf, 2, 3, np.inf],
        "labels": ["2", "3", "4"],
    },
    "abc": {
        "bins": [-np.inf, 49, 79, np.inf],
        "labels": ["Low", "Moderate", "High"],
    },
    "gds": {
        "bins": [-np.inf, 9, np.inf],
        "labels": ["No depression", "Depression"],
    },
    "moca": {
        "bins": [-np.inf, 22, np.inf],
        "labels": ["Mild", "Normal"],
    },
    "mmse": {
        "bins": [-np.inf, 24, np.inf],
        "labels": ["Dementia", "Mild"],
    },
    "ledd": {
        "bins": [-np.inf, 399, 699, np.inf],
        "labels": ["Low", "Medium", "High"],
    },
}

FACTOR_LEVEL_ORDER = {
    "Phenotype": None,
    "FOG": ["No", "Yes"],
    "H&Y stage": ["2", "3", "4"],
}

TIMEPOINT_MAP = {
    "F2": {
        "phenotype": "Motor_Phenotype_t36",
        "updrs_iii": "UPDRS_III_t36",
        "hy": "HY_t36",
        "abc": "ABC_t36",
        "gds": "GDS_t36",
        "moca": "MoCA_total_t36",
        "mmse": "MMSE_total_t36",
        "fog_binary": "NFOG_Binary_t36",
        "ledd": "LEDD_t36",
    },
    "F3": {
        "phenotype": "Motor_Phenotype_t54",
        "updrs_iii": "UPDRS_III_t54",
        "hy": "HY_t54",
        "abc": "ABC_t54",
        "gds": "GDS_t54",
        "moca": "MoCA_total_t54",
        "mmse": "MMSE_total_t54",
        "fog_binary": "NFOG_Binary_t54",
        "ledd": "LEDD_t54",
    },
    "F4": {
        "phenotype": "Motor_Phenotype_t72",
        "updrs_iii": "UPDRS_III_t72",
        "hy": "HY_t72",
        "abc": "ABC_t72",
        "gds": "GDS_t72",
        "moca": "MoCA_total_t72",
        "mmse": "MMSE_total_t72",
        "fog_binary": "NFOG_Binary_t72",
        "ledd": "LEDD_t72",
    },
}


# ============================================================
# FILENAME PARSING
# Example: 20140311-111045-INGP103F3_SI.h5
# ============================================================

FILENAME_RE = re.compile(
    r"^\d{8}-\d{6}-(?P<prefix>ING[CP])(?P<subject_id>\d{3})(?P<timepoint>F[234])_(?P<task>SI|SC)\.h5$",
    re.IGNORECASE,
)

COHORT_MAP = {
    "INGC": "Control",
    "INGP": "PD",
}

TASK_LABEL_MAP = {
    "SI": "Interm",
    "SC": "Cont",
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def standardize_cohort(series: pd.Series) -> pd.Series:
    mapping = {
        "p": "PD",
        "pd": "PD",
        "c": "Control",
        "control": "Control",
    }
    cleaned = series.astype(str).str.strip().str.lower()
    return cleaned.map(mapping).fillna(series.astype(str).str.strip())


def parse_filename(filename: str) -> dict[str, str | None]:
    """
    Parse trial filename.

    Example:
        20140311-111045-INGP103F3_SI.h5
    """
    name = Path(filename).name
    match = FILENAME_RE.match(name)

    if not match:
        return {
            "cohort_prefix": None,
            "cohort_from_filename": None,
            "subject_id": None,
            "subject_code": None,
            "timepoint": None,
            "task_code": None,
            "walktask": None,
        }

    cohort_prefix = match.group("prefix").upper()
    subject_id = match.group("subject_id")
    timepoint = match.group("timepoint").upper()
    task_code = match.group("task").upper()

    return {
        "cohort_prefix": cohort_prefix,
        "cohort_from_filename": COHORT_MAP.get(cohort_prefix),
        "subject_id": subject_id,
        "subject_code": f"{cohort_prefix}{subject_id}",
        "timepoint": timepoint,
        "task_code": task_code,
        "walktask": TASK_LABEL_MAP.get(task_code),
    }


def normalize_filter_to_list(value: str | list[str] | None) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return [value.strip().upper()]
    return [str(v).strip().upper() for v in value]


def apply_trial_filters(
    df: pd.DataFrame,
    timepoint_filter: str | list[str] | None = None,
    task_filter: str | list[str] | None = None,
) -> pd.DataFrame:
    out = df.copy()

    timepoint_filter = normalize_filter_to_list(timepoint_filter)
    task_filter = normalize_filter_to_list(task_filter)

    if timepoint_filter is not None:
        out = out[out["timepoint"].isin(timepoint_filter)].copy()

    if task_filter is not None:
        out = out[out["task_code"].isin(task_filter)].copy()

    return out


def sanitize_label(value: Any) -> str:
    if pd.isna(value):
        return "Unknown"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if float(value).is_integer():
            return str(int(value))
        return f"{float(value):.2f}"
    text = str(value).strip()
    return text if text else "Unknown"


def normalize_fog_value(value: Any) -> str:
    if pd.isna(value):
        return "Unknown"

    text = str(value).strip().lower()

    if text in {"1", "1.0", "yes", "y", "true"}:
        return "Yes"
    if text in {"0", "0.0", "no", "n", "false"}:
        return "No"

    try:
        numeric = float(text)
        return "Yes" if numeric > 0 else "No"
    except Exception:
        return "Unknown"


def bin_numeric_value(value: Any, bins: list[float], labels: list[str]) -> str:
    if pd.isna(value):
        return "Unknown"

    try:
        x = float(value)
    except Exception:
        return "Unknown"

    for i, label in enumerate(labels):
        lower = bins[i]
        upper = bins[i + 1]
        if i == 0:
            if x <= upper:
                return label
        else:
            if lower < x <= upper:
                return label

    return "Unknown"


# ============================================================
# LOADING
# ============================================================

def load_gait_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Gait CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    required = {"algo", "cohort", "event_type", "filename", "f1"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Gait CSV missing required columns: {sorted(missing)}")

    df["algo"] = df["algo"].astype(str).str.strip()
    df["cohort"] = standardize_cohort(df["cohort"])
    df["event_type"] = df["event_type"].astype(str).str.strip().str.upper()
    df["filename"] = df["filename"].astype(str).str.strip()
    df["f1"] = pd.to_numeric(df["f1"], errors="coerce")
    return df


def load_laterality_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Laterality CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    required = {"algo", "cohort", "event_type", "filename", "accuracy"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Laterality CSV missing required columns: {sorted(missing)}")

    df["algo"] = df["algo"].astype(str).str.strip()
    df["cohort"] = standardize_cohort(df["cohort"])
    df["event_type"] = df["event_type"].astype(str).str.strip().str.upper()
    df["filename"] = df["filename"].astype(str).str.strip()
    df["accuracy"] = pd.to_numeric(df["accuracy"], errors="coerce")
    return df


def load_metadata_excel(xlsx_path: Path) -> pd.DataFrame:
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Metadata Excel not found: {xlsx_path}")

    df = pd.read_excel(xlsx_path)
    df.columns = [c.strip() for c in df.columns]

    if "First_name" not in df.columns:
        raise ValueError("Metadata Excel must contain 'First_name'")

    df["First_name"] = df["First_name"].astype(str).str.strip().str.upper()
    return df


# ============================================================
# MERGING AND CLINICAL ATTACHMENT
# ============================================================

def merge_trial_metrics(gait_df: pd.DataFrame, laterality_df: pd.DataFrame) -> pd.DataFrame:
    merge_keys = ["algo", "cohort", "event_type", "filename"]

    merged = pd.merge(
        gait_df[merge_keys + ["f1"]],
        laterality_df[merge_keys + ["accuracy"]],
        on=merge_keys,
        how="inner",
        validate="one_to_one",
    )

    parsed = merged["filename"].apply(parse_filename).apply(pd.Series)
    merged = pd.concat([merged, parsed], axis=1)
    merged = merged.loc[:, ~merged.columns.duplicated()].copy()

    return merged


def attach_clinical_factors(per_trial_df: pd.DataFrame, metadata_df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach raw clinical values using subject_code and the trial timepoint.
    """
    factor_keys = [
        "phenotype",
        "updrs_iii",
        "hy",
        "abc",
        "gds",
        "moca",
        "mmse",
        "fog_binary",
        "ledd",
    ]

    metadata_lookup = metadata_df.set_index("First_name", drop=False)
    rows = []

    for _, trial in per_trial_df.iterrows():
        out = trial.to_dict()

        for key in factor_keys:
            out[key] = np.nan

        subject_code = trial.get("subject_code")
        timepoint = trial.get("timepoint")

        if pd.isna(subject_code) or pd.isna(timepoint) or subject_code not in metadata_lookup.index:
            rows.append(out)
            continue

        timepoint_map = TIMEPOINT_MAP.get(str(timepoint).upper())
        if timepoint_map is None:
            rows.append(out)
            continue

        meta_row = metadata_lookup.loc[subject_code]
        if isinstance(meta_row, pd.DataFrame):
            meta_row = meta_row.iloc[0]

        for key in factor_keys:
            source_col = timepoint_map.get(key)
            if source_col is not None and source_col in meta_row.index:
                out[key] = meta_row[source_col]

        rows.append(out)

    df = pd.DataFrame(rows)

    numeric_cols = ["updrs_iii", "hy", "abc", "gds", "moca", "mmse", "ledd"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Discrete grouped variables
    df["phenotype_group"] = df["phenotype"].apply(sanitize_label)

    for col, cfg in NUMERIC_BIN_CONFIG.items():
        df[f"{col}_group"] = df[col].apply(lambda x: bin_numeric_value(x, cfg["bins"], cfg["labels"]))

    df["fog_binary"] = df["fog_binary"].apply(normalize_fog_value)
    df["fog_group"] = df["fog_binary"]

    return df


# ============================================================
# STATS FOR DISCRETE VARIABLES
# ============================================================

def get_ordered_levels(df: pd.DataFrame, factor_name: str, group_col: str) -> list[str]:
    levels = [sanitize_label(v) for v in df[group_col].dropna().tolist()]
    levels = list(dict.fromkeys(levels))

    if DROP_UNKNOWN_LEVELS:
        levels = [level for level in levels if level != "Unknown"]

    custom_order = FACTOR_LEVEL_ORDER.get(factor_name)
    if custom_order is not None:
        return [level for level in custom_order if level in levels]

    return sorted(levels)


def summarize_metric_by_group(
    df: pd.DataFrame,
    group_col: str,
    metric_col: str,
    ordered_levels: list[str],
) -> pd.DataFrame:
    rows = []

    for level in ordered_levels:
        values = pd.to_numeric(df.loc[df[group_col] == level, metric_col], errors="coerce").dropna()

        rows.append(
            {
                "level": level,
                "metric": metric_col,
                "n": int(values.shape[0]),
                "mean": float(values.mean()) if len(values) > 0 else np.nan,
                "std": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
                "median": float(values.median()) if len(values) > 0 else np.nan,
                "q1": float(values.quantile(0.25)) if len(values) > 0 else np.nan,
                "q3": float(values.quantile(0.75)) if len(values) > 0 else np.nan,
                "min": float(values.min()) if len(values) > 0 else np.nan,
                "max": float(values.max()) if len(values) > 0 else np.nan,
            }
        )

    return pd.DataFrame(rows)


def pairwise_mannwhitney_bonferroni(
    df: pd.DataFrame,
    group_col: str,
    metric_col: str,
    ordered_levels: list[str],
) -> pd.DataFrame:
    valid_results = []
    insufficient = []

    for group_a, group_b in combinations(ordered_levels, 2):
        x = pd.to_numeric(df.loc[df[group_col] == group_a, metric_col], errors="coerce").dropna().to_numpy()
        y = pd.to_numeric(df.loc[df[group_col] == group_b, metric_col], errors="coerce").dropna().to_numpy()

        if len(x) < MIN_SAMPLES_PER_LEVEL or len(y) < MIN_SAMPLES_PER_LEVEL:
            insufficient.append(
                {
                    "metric": metric_col,
                    "group_1": group_a,
                    "group_2": group_b,
                    "n_1": len(x),
                    "n_2": len(y),
                    "statistic": np.nan,
                    "p_uncorrected": np.nan,
                    "p_bonferroni": np.nan,
                    "significant": False,
                    "note": "Insufficient samples",
                }
            )
            continue

        statistic, p_value = stats.mannwhitneyu(x, y, alternative="two-sided")
        valid_results.append((group_a, group_b, len(x), len(y), float(statistic), float(p_value)))

    n_comparisons = len(valid_results)
    rows = []

    for group_a, group_b, n1, n2, statistic, p_value in valid_results:
        p_bonf = min(1.0, p_value * n_comparisons) if n_comparisons > 0 else p_value
        rows.append(
            {
                "metric": metric_col,
                "group_1": group_a,
                "group_2": group_b,
                "n_1": n1,
                "n_2": n2,
                "statistic": statistic,
                "p_uncorrected": p_value,
                "p_bonferroni": p_bonf,
                "significant": bool(p_bonf < ALPHA),
                "note": "",
            }
        )

    rows.extend(insufficient)
    out = pd.DataFrame(rows)

    if not out.empty:
        out = out.sort_values(by=["group_1", "group_2"]).reset_index(drop=True)

    return out


def run_discrete_statistical_tests(
    df: pd.DataFrame,
    group_col: str,
    metric_col: str,
    ordered_levels: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid_levels = []
    arrays = []

    for level in ordered_levels:
        values = pd.to_numeric(df.loc[df[group_col] == level, metric_col], errors="coerce").dropna().to_numpy()
        if len(values) >= MIN_SAMPLES_PER_LEVEL:
            valid_levels.append(level)
            arrays.append(values)

    if len(valid_levels) < 2:
        omnibus = pd.DataFrame(
            [{
                "metric": metric_col,
                "test": "not_run",
                "n_levels": len(valid_levels),
                "statistic": np.nan,
                "p_value": np.nan,
                "significant": False,
                "note": "Fewer than two valid levels",
            }]
        )
        return omnibus, pd.DataFrame()

    if len(valid_levels) == 2:
        statistic, p_value = stats.mannwhitneyu(arrays[0], arrays[1], alternative="two-sided")

        omnibus = pd.DataFrame(
            [{
                "metric": metric_col,
                "test": "mannwhitneyu",
                "n_levels": 2,
                "statistic": float(statistic),
                "p_value": float(p_value),
                "significant": bool(p_value < ALPHA),
                "note": "",
            }]
        )

        posthoc = pd.DataFrame(
            [{
                "metric": metric_col,
                "group_1": valid_levels[0],
                "group_2": valid_levels[1],
                "n_1": len(arrays[0]),
                "n_2": len(arrays[1]),
                "statistic": float(statistic),
                "p_uncorrected": float(p_value),
                "p_bonferroni": float(p_value),
                "significant": bool(p_value < ALPHA),
                "note": "",
            }]
        )

        return omnibus, posthoc

    statistic, p_value = stats.kruskal(*arrays)

    omnibus = pd.DataFrame(
        [{
            "metric": metric_col,
            "test": "kruskal",
            "n_levels": len(valid_levels),
            "statistic": float(statistic),
            "p_value": float(p_value),
            "significant": bool(p_value < ALPHA),
            "note": "",
        }]
    )

    posthoc = pairwise_mannwhitney_bonferroni(df, group_col, metric_col, valid_levels)
    return omnibus, posthoc


# ============================================================
# PLOTTING HELPERS
# ============================================================

def style_axes(ax: plt.Axes) -> None:
    ax.grid(True, alpha=GRAPHICS["grid_alpha"], linestyle=GRAPHICS["grid_linestyle"], color=GRID_COLOR)
    for spine in ax.spines.values():
        spine.set_linewidth(GRAPHICS["axis_spine_linewidth"])
    ax.tick_params(axis="both", labelsize=GRAPHICS["tick_label_fontsize"])
    ax.set_facecolor("white")


def compute_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    rho, p_value = stats.spearmanr(x, y)
    return float(rho), float(p_value)


def fit_linear_regression(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    slope, intercept = np.polyfit(x, y, deg=1)
    x_line = np.linspace(np.min(x), np.max(x), 200)
    y_line = slope * x_line + intercept
    return x_line, y_line, float(slope), float(intercept)


def add_n_annotations(ax: plt.Axes, counts: list[int]) -> None:
    for idx, count in enumerate(counts, start=1):
        ax.text(
            idx,
            0.03,
            f"n={count}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=GRAPHICS["n_annotation_fontsize"],
        )


def add_median_annotations(ax: plt.Axes, medians: list[float]) -> None:
    for idx, median in enumerate(medians, start=1):
        if pd.isna(median):
            continue
        ax.text(
            idx,
            median,
            f"{median:.2f}",
            ha="center",
            va="center",
            fontsize=GRAPHICS["annotation_fontsize"],
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": GRAPHICS["median_text_bbox_alpha"],
                "pad": 1.5,
            },
        )


# ============================================================
# SCATTER PANELS (CONTINUOUS VARIABLES)
# ============================================================

def draw_continuous_scatter_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    x_label: str,
    y_label: str,
    y_limits: tuple[float, float] | None = None,
) -> dict[str, Any]:
    sub = df[[x_col, y_col]].copy()
    sub[x_col] = pd.to_numeric(sub[x_col], errors="coerce")
    sub[y_col] = pd.to_numeric(sub[y_col], errors="coerce")
    sub = sub.dropna()

    result = {
        "factor": title,
        "metric": y_col,
        "n": int(len(sub)),
        "spearman_rho": np.nan,
        "spearman_p": np.nan,
        "significant": False,
        "slope": np.nan,
        "intercept": np.nan,
    }

    if len(sub) < MIN_POINTS_FOR_SCATTER or sub[x_col].nunique() < 2 or sub[y_col].nunique() < 2:
        ax.set_title(f"{title}\nNot enough variation", fontsize=GRAPHICS["subplot_title_fontsize"], pad=GRAPHICS["title_pad"])
        ax.axis("off")
        return result

    x = sub[x_col].to_numpy(dtype=float)
    y = sub[y_col].to_numpy(dtype=float)

    rho, p_value = compute_spearman(x, y)
    significant = bool(p_value < ALPHA)

    x_line, y_line, slope, intercept = fit_linear_regression(x, y)

    ax.scatter(
        x,
        y,
        s=GRAPHICS["point_size"],
        color=POINT_COLOR,
        alpha=GRAPHICS["point_alpha"],
        edgecolors="none",
        zorder=2,
    )

    ax.plot(
        x_line,
        y_line,
        color=REGRESSION_LINE_COLOR,
        linewidth=GRAPHICS["line_width"],
        zorder=3,
    )

    significance_text = "significant" if significant else "n.s."
    ax.set_title(
        f"{title}\nρ={rho:.2f}, p={p_value:.3g} ({significance_text})",
        fontsize=GRAPHICS["subplot_title_fontsize"],
        color=TITLE_COLOR,
        pad=GRAPHICS["title_pad"],
    )

    ax.set_xlabel(x_label, fontsize=GRAPHICS["axis_label_fontsize"])
    ax.set_ylabel(y_label, fontsize=GRAPHICS["axis_label_fontsize"])
    style_axes(ax)

    if y_limits is not None:
        ax.set_ylim(*y_limits)

    result.update(
        {
            "spearman_rho": rho,
            "spearman_p": p_value,
            "significant": significant,
            "slope": slope,
            "intercept": intercept,
        }
    )
    return result


# ============================================================
# BOXPLOT PANELS (DISCRETE VARIABLES)
# ============================================================

def get_boxplot_palette(n_levels: int) -> list[str]:
    if len(DISCRETE_BOX_COLORS) >= n_levels:
        return DISCRETE_BOX_COLORS[:n_levels]
    return [DISCRETE_BOX_COLORS[i % len(DISCRETE_BOX_COLORS)] for i in range(n_levels)]


def draw_discrete_boxplot_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    factor_name: str,
    group_col: str,
    metric_col: str,
    y_label: str,
    y_limits: tuple[float, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered_levels = get_ordered_levels(df, factor_name, group_col)

    if len(ordered_levels) < 2:
        ax.set_title(f"{factor_name}\nNot enough levels", fontsize=GRAPHICS["subplot_title_fontsize"], pad=GRAPHICS["title_pad"])
        ax.axis("off")
        return pd.DataFrame(), pd.DataFrame()

    data_arrays = [
        pd.to_numeric(df.loc[df[group_col] == level, metric_col], errors="coerce").dropna().to_numpy()
        for level in ordered_levels
    ]

    counts = [len(arr) for arr in data_arrays]
    medians = [float(np.median(arr)) if len(arr) > 0 else np.nan for arr in data_arrays]

    summary_df = summarize_metric_by_group(df, group_col, metric_col, ordered_levels)
    omnibus_df, posthoc_df = run_discrete_statistical_tests(df, group_col, metric_col, ordered_levels)

    boxplot = ax.boxplot(
        data_arrays,
        labels=ordered_levels,
        widths=GRAPHICS["box_width"],
        patch_artist=True,
        showfliers=GRAPHICS["show_fliers"],
        medianprops={"linewidth": GRAPHICS["median_linewidth"], "color": "black"},
        boxprops={"linewidth": GRAPHICS["box_linewidth"]},
        whiskerprops={"linewidth": GRAPHICS["whisker_linewidth"]},
        capprops={"linewidth": GRAPHICS["cap_linewidth"]},
    )

    palette = get_boxplot_palette(len(ordered_levels))
    for patch, color in zip(boxplot["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(GRAPHICS["box_alpha"])

    title_note = ""
    if not omnibus_df.empty:
        test_name = str(omnibus_df.iloc[0]["test"])
        p_value = omnibus_df.iloc[0]["p_value"]
        if pd.notna(p_value):
            significance_text = "significant" if p_value < ALPHA else "n.s."
            if test_name == "mannwhitneyu":
                title_note = f"\nMWU p={p_value:.3g} ({significance_text})"
            elif test_name == "kruskal":
                title_note = f"\nKW p={p_value:.3g} ({significance_text})"

    ax.set_title(f"{factor_name}{title_note}", fontsize=GRAPHICS["subplot_title_fontsize"], pad=GRAPHICS["title_pad"])
    ax.set_ylabel(y_label, fontsize=GRAPHICS["axis_label_fontsize"])
    ax.tick_params(axis="x", rotation=GRAPHICS["x_tick_rotation"])
    style_axes(ax)

    add_n_annotations(ax, counts)
    add_median_annotations(ax, medians)

    if y_limits is not None:
        ax.set_ylim(*y_limits)

    summary_df = summary_df.copy()
    summary_df["factor"] = factor_name
    summary_df["levels"] = " | ".join(ordered_levels)

    stats_parts = []
    if not omnibus_df.empty:
        omnibus_df = omnibus_df.copy()
        omnibus_df["factor"] = factor_name
        omnibus_df["levels"] = " | ".join(ordered_levels)
        stats_parts.append(omnibus_df)

    if not posthoc_df.empty:
        posthoc_df = posthoc_df.copy()
        posthoc_df["factor"] = factor_name
        posthoc_df["levels"] = " | ".join(ordered_levels)
        stats_parts.append(posthoc_df)

    stats_df = pd.concat(stats_parts, ignore_index=True) if stats_parts else pd.DataFrame()
    return summary_df, stats_df


# ============================================================
# FIGURE CREATION
# ============================================================

def create_mixed_figure(
    df: pd.DataFrame,
    metric_col: str,
    metric_title: str,
    y_label: str,
    output_png: Path,
    output_pdf: Path,
    output_summary_csv: Path,
    output_stats_csv: Path,
) -> None:
    """
    Create a 2 x 3 figure:
    - top row: continuous variables as scatter plots
    - bottom row: discrete variables as boxplots
    """
    fig, axes = plt.subplots(2, 3, figsize=GRAPHICS["figure_size"], dpi=GRAPHICS["figure_dpi"])
    fig.suptitle(metric_title, fontsize=GRAPHICS["suptitle_fontsize"])

    summary_parts = []
    stats_parts = []

    # ------------------------
    # Top row: continuous
    # ------------------------

    for ax, factor_cfg in zip(axes[0], CONTINUOUS_FACTORS):
        y_limits = (0.7, 1.0) if metric_col == "f1" else (0.6, 1.05)  # (-0.05, 1.05)
        if metric_col == "accuracy" and factor_cfg['name'] == "fog":
            y_limits = (0.6, 1.05)

        result = draw_continuous_scatter_panel(
            ax=ax,
            df=df,
            x_col=factor_cfg["raw_col"],
            y_col=metric_col,
            title=factor_cfg["name"],
            x_label=factor_cfg["xlabel"],
            y_label=y_label,
            y_limits=y_limits,
        )

        stats_parts.append(pd.DataFrame([result]))

    # ------------------------
    # Bottom row: discrete
    # ------------------------
    for ax, factor_cfg in zip(axes[1], DISCRETE_FACTORS):
        df_factor = df.copy()

        if DROP_UNKNOWN_LEVELS:
            df_factor = df_factor[df_factor[factor_cfg["group_col"]] != "Unknown"].copy()

        summary_df, stats_df = draw_discrete_boxplot_panel(
            ax=ax,
            df=df_factor,
            factor_name=factor_cfg["name"],
            group_col=factor_cfg["group_col"],
            metric_col=metric_col,
            y_label=y_label,
            y_limits=y_limits,
        )

        if not summary_df.empty:
            summary_parts.append(summary_df)

        if not stats_df.empty:
            stats_parts.append(stats_df)

    plt.subplots_adjust(wspace=GRAPHICS["wspace"], hspace=GRAPHICS["hspace"])
    fig.savefig(output_png, dpi=GRAPHICS["figure_dpi"], bbox_inches="tight")
    fig.savefig(output_pdf, dpi=GRAPHICS["figure_dpi"], bbox_inches="tight")
    plt.close(fig)

    if summary_parts:
        pd.concat(summary_parts, ignore_index=True).to_csv(output_summary_csv, index=False)

    if stats_parts:
        pd.concat(stats_parts, ignore_index=True).to_csv(output_stats_csv, index=False)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    print("Loading input files...")
    gait_df = load_gait_csv(GAIT_CSV)
    laterality_df = load_laterality_csv(LATERALITY_CSV)
    metadata_df = load_metadata_excel(METADATA_XLSX)

    print("Filtering the selected algorithm...")
    gait_df = gait_df[gait_df["algo"] == ALGORITHM_TO_ANALYZE].copy()
    laterality_df = laterality_df[laterality_df["algo"] == ALGORITHM_TO_ANALYZE].copy()

    print("Merging trial-level gait and laterality data...")
    merged_df = merge_trial_metrics(gait_df, laterality_df)

    print("Applying preliminary trial filters...")
    merged_df = apply_trial_filters(
        merged_df,
        timepoint_filter=TIMEPOINT_FILTER,
        task_filter=TASK_FILTER,
    )

    merged_df = merged_df[merged_df["event_type"] == EVENT_TYPE_TO_ANALYZE].copy()

    print(f"Trials remaining after filters: {len(merged_df)}")
    if merged_df.empty:
        raise RuntimeError("No trials left after applying algorithm / event / timepoint / task filters.")

    print("Attaching clinical factors...")
    analysis_df = attach_clinical_factors(merged_df, metadata_df)

    analysis_df = analysis_df[analysis_df["cohort"] == "PD"].copy()
    if analysis_df.empty:
        raise RuntimeError("No PD trials found after filtering cohort == 'PD'.")

    analysis_df.to_csv(OUTPUT_DIR / "merged_pd_trials_used.csv", index=False)

    print("\nPreview of the analysis table:")
    print(
        analysis_df[
            [
                "filename",
                "algo",
                "cohort",
                "event_type",
                "subject_code",
                "timepoint",
                "task_code",
                "updrs_iii",
                "moca",
                "ledd",
                "fog_group",
                "phenotype_group",
                "hy_group",
                "f1",
                "accuracy",
            ]
        ].head(10)
    )

    # Figure 1: F1 score
    create_mixed_figure(
        df=analysis_df,
        metric_col="f1",
        metric_title="Initial contact detection (F1 score)",
        y_label="F1 score",
        output_png=OUTPUT_DIR / "clinical_mixed_analysis_f1.png",
        output_pdf=OUTPUT_DIR / "clinical_mixed_analysis_f1.pdf",
        output_summary_csv=OUTPUT_DIR / "clinical_mixed_analysis_f1_summary.csv",
        output_stats_csv=OUTPUT_DIR / "clinical_mixed_analysis_f1_stats.csv",
    )

    # Figure 2: Laterality accuracy
    create_mixed_figure(
        df=analysis_df,
        metric_col="accuracy",
        metric_title="Left-right classification accuracy",
        y_label="Left-right accuracy",
        output_png=OUTPUT_DIR / "clinical_mixed_analysis_accuracy.png",
        output_pdf=OUTPUT_DIR / "clinical_mixed_analysis_accuracy.pdf",
        output_summary_csv=OUTPUT_DIR / "clinical_mixed_analysis_accuracy_summary.csv",
        output_stats_csv=OUTPUT_DIR / "clinical_mixed_analysis_accuracy_stats.csv",
    )

    print("\nAll analyses completed.")
    print(f"Results saved under: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()