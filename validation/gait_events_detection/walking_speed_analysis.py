"""
walking_speed_analysis.py

Association between walking speed and trial-level model performance.

This script:
- loads per-trial gait event metrics and laterality metrics
- keeps only the TCN algorithm
- extracts cohort / subject / timepoint / task from trial filename
- computes walking speed (m/s) from Paolo_step_data.xlsx as the mean of Stp_Vel per trial
- attaches walking speed to each trial
- creates one figure for Controls and one figure for PD
- each figure contains 2 x 3 scatter plots:
    rows: IC, FC
    columns: F1, MAE, laterality accuracy
- each point is one trial
- titles report Spearman correlation coefficient and p-value
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


# ============================================================
# PATHS / CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

STEP_DATA_XLSX = ROOT / "data" / "Paolo_step_data.xlsx"
BASE_DIR = Path(__file__).resolve().parents[0] / "results" / "_analysis_plots"

GAIT_CSV = BASE_DIR / "per_trial_metrics_ss_optimized.csv"
LATERALITY_CSV = BASE_DIR / "per_trial_laterality.csv"

OUTPUT_DIR = Path(__file__).resolve().parents[0] / "results" / "_walking_speed_confounding_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALGORITHM_TO_ANALYZE = "TCN"
EVENT_TYPES = ["IC", "FC"]
ALPHA = 0.001
MIN_POINTS_PER_PANEL = 3
# Optional preliminary filters on trials
# Use None to keep all values
TIMEPOINT_FILTER = ["F3"]          # examples: None, "F2", ["F2", "F3"]
TASK_FILTER = ["SI"]              # examples: None, "SI", ["SI", "SC"]

# ============================================================
# GRAPHICS
# ============================================================

GRAPHICS = {
    "figure_size": (15, 9),
    "figure_dpi": 300,
    "suptitle_fontsize": 18,
    "subplot_title_fontsize": 11,
    "axis_label_fontsize": 24,
    "tick_label_fontsize": 20,
    "grid_alpha": 0.20,
    "grid_linestyle": "--",
    "axis_spine_linewidth": 1.0,
    "point_size": 32,
    "point_alpha": 0.50,
    "line_width": 2.0,
    "title_pad": 8,
    "wspace": 0.5,
    "hspace": 0.32,
}

plt.rcParams["font.family"] = "Times New Roman"#"sans-serif"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

POINT_COLOR = "#8EC5E8"
REGRESSION_LINE_COLOR = "#000000"
GRID_COLOR = "#D0D0D0"
TITLE_COLOR = "#111111"


# ============================================================
# FILENAME PARSING
# Example: 20140311-111045-INGC103F2_SI.h5
# ============================================================

FILENAME_RE = re.compile(
    r"^\d{8}-\d{6}-(?P<prefix>ING[CP])(?P<subject_id>\d{3})(?P<timepoint>F[234])_(?P<task>SI|SC)\.h5$",
    re.IGNORECASE,
)

COHORT_MAP = {
    "INGC": "Control",
    "INGP": "PD",
}

TASK_MAP = {
    "SI": "Interm",
    "SC": "Cont",
}


# ============================================================
# HELPERS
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
    Parse full trial filename.

    Example:
        20140311-111045-INGC103F2_SI.h5

    Returns:
        cohort_prefix: INGC / INGP
        cohort_from_filename: Control / PD
        subject_id: 103
        subject_code: INGC103
        first_name: INGC103F2
        timepoint: F2
        task_code: SI / SC
        walktask: Interm / Cont
    """
    name = Path(filename).name
    match = FILENAME_RE.match(name)

    if not match:
        return {
            "cohort_prefix": None,
            "cohort_from_filename": None,
            "subject_id": None,
            "subject_code": None,
            "first_name": None,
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
        "first_name": f"{cohort_prefix}{subject_id}{timepoint}",
        "timepoint": timepoint,
        "task_code": task_code,
        "walktask": TASK_MAP.get(task_code),
    }


def style_axes(ax: plt.Axes) -> None:
    ax.grid(True, alpha=GRAPHICS["grid_alpha"], linestyle=GRAPHICS["grid_linestyle"], color=GRID_COLOR)
    for spine in ax.spines.values():
        spine.set_linewidth(GRAPHICS["axis_spine_linewidth"])
    ax.tick_params(axis="both", labelsize=GRAPHICS["tick_label_fontsize"])
    ax.set_facecolor("white")


def compute_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    rho, p = stats.spearmanr(x, y)
    return float(rho), float(p)


def fit_linear_regression(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    slope, intercept = np.polyfit(x, y, deg=1)
    x_line = np.linspace(np.min(x), np.max(x), 200)
    y_line = slope * x_line + intercept
    return x_line, y_line, float(slope), float(intercept)


# ============================================================
# LOADING
# ============================================================

def load_gait_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Gait CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    required = {"algo", "cohort", "event_type", "filename", "f1", "mae"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Gait CSV missing required columns: {sorted(missing)}")

    df["algo"] = df["algo"].astype(str).str.strip()
    df["cohort"] = standardize_cohort(df["cohort"])
    df["event_type"] = df["event_type"].astype(str).str.strip().str.upper()
    df["filename"] = df["filename"].astype(str).str.strip()
    df["f1"] = pd.to_numeric(df["f1"], errors="coerce")
    df["mae"] = pd.to_numeric(df["mae"], errors="coerce")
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


def load_step_data_excel(xlsx_path: Path) -> pd.DataFrame:
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Step-data Excel not found: {xlsx_path}")

    df = pd.read_excel(xlsx_path)
    df.columns = [c.strip() for c in df.columns]

    required = {"First_name", "WalkTask", "Stp_Vel"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Paolo_step_data.xlsx missing required columns: {sorted(missing)}")

    df["First_name"] = df["First_name"].astype(str).str.strip().str.upper()
    df["WalkTask"] = df["WalkTask"].astype(str).str.strip()
    df["Stp_Vel"] = pd.to_numeric(df["Stp_Vel"], errors="coerce")

    return df

def normalize_filter_to_list(value: str | list[str] | None) -> list[str] | None:
    """
    Convert a user filter to a normalized uppercase list.
    None stays None.
    """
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
    """
    Filter trial-level rows using parsed filename information.
    Expects columns:
        - timepoint
        - task_code
    """
    out = df.copy()

    timepoint_filter = normalize_filter_to_list(timepoint_filter)
    task_filter = normalize_filter_to_list(task_filter)

    if timepoint_filter is not None:
        out = out[out["timepoint"].isin(timepoint_filter)].copy()

    if task_filter is not None:
        out = out[out["task_code"].isin(task_filter)].copy()

    return out
# ============================================================
# WALKING SPEED FROM PAOLO_step_data.xlsx
# ============================================================

def build_trial_speed_lookup(step_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute walking speed per trial as the mean of Stp_Vel across all rows
    belonging to the same trial definition:

        First_name + WalkTask

    where:
        First_name = subject + timepoint, e.g. INGC001F2
        WalkTask   = Cont or Interm
    """
    sub = step_df[["First_name", "WalkTask", "Stp_Vel"]].copy()
    sub = sub.dropna(subset=["First_name", "WalkTask", "Stp_Vel"])

    lookup = (
        sub.groupby(["First_name", "WalkTask"], as_index=False)
        .agg(
            walking_speed_mps=("Stp_Vel", "mean"),
            n_steps=("Stp_Vel", "count"),
        )
    )

    return lookup


# ============================================================
# MERGING
# ============================================================

def merge_trial_metrics(gait_df: pd.DataFrame, laterality_df: pd.DataFrame) -> pd.DataFrame:
    merge_keys = ["algo", "cohort", "event_type", "filename"]

    merged = pd.merge(
        gait_df[merge_keys + ["f1", "mae"]],
        laterality_df[merge_keys + ["accuracy"]],
        on=merge_keys,
        how="inner",
        validate="one_to_one",
    )

    parsed = merged["filename"].apply(parse_filename).apply(pd.Series)
    merged = pd.concat([merged, parsed], axis=1)

    # Safety against duplicate column names
    merged = merged.loc[:, ~merged.columns.duplicated()].copy()

    return merged


def attach_walking_speed(per_trial_df: pd.DataFrame, step_df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach walking speed to each trial using:
        filename -> first_name, walktask
        step_df  -> mean Stp_Vel grouped by First_name + WalkTask
    """
    speed_lookup = build_trial_speed_lookup(step_df)

    merged = per_trial_df.merge(
        speed_lookup,
        how="left",
        left_on=["first_name", "walktask"],
        right_on=["First_name", "WalkTask"],
    )

    return merged


# ============================================================
# PLOTTING
# ============================================================

def create_scatter_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title_prefix: str,
    x_label: str,
    y_label: str,
    y_limits: tuple[float, float] | None = None,
) -> dict[str, Any]:
    sub = df[[x_col, y_col]].copy()
    sub[x_col] = pd.to_numeric(sub[x_col], errors="coerce")
    sub[y_col] = pd.to_numeric(sub[y_col], errors="coerce")
    sub = sub.dropna()

    result = {
        "panel": title_prefix,
        "n": int(len(sub)),
        "spearman_rho": np.nan,
        "spearman_p": np.nan,
        "significant": False,
        "slope": np.nan,
        "intercept": np.nan,
    }

    if len(sub) < MIN_POINTS_PER_PANEL or sub[x_col].nunique() < 2 or sub[y_col].nunique() < 2:
        # ax.set_title(f"{title_prefix}\nNot enough variation", fontsize=GRAPHICS["subplot_title_fontsize"], pad=GRAPHICS["title_pad"])
        ax.axis("off")
        return result

    x = sub[x_col].to_numpy(dtype=float)
    y = sub[y_col].to_numpy(dtype=float)

    rho, p = compute_spearman(x, y)
    significant = bool(p < ALPHA)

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

    sig_text = "significant" if significant else "not significant"
    # title = f"{title_prefix}\nSpearman rho = {rho:.2f}, p = {p:.3g} ({sig_text})"
    # ax.set_title(title, fontsize=GRAPHICS["subplot_title_fontsize"], color=TITLE_COLOR, pad=GRAPHICS["title_pad"])

    # ax.set_xlabel(x_label, fontsize=GRAPHICS["axis_label_fontsize"])
    ax.set_ylabel(y_label, fontsize=GRAPHICS["axis_label_fontsize"])
    style_axes(ax)

    if y_limits is not None:
        ax.set_ylim(*y_limits)

    result.update({
        "spearman_rho": rho,
        "spearman_p": p,
        "significant": significant,
        "slope": slope,
        "intercept": intercept,
    })
    return result


def create_cohort_figure(
    df_cohort: pd.DataFrame,
    cohort_name: str,
    output_png: Path,
    output_pdf: Path,
    output_csv: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=GRAPHICS["figure_size"], dpi=GRAPHICS["figure_dpi"])
    # fig.suptitle(
    #     f"{cohort_name} - Walking speed vs trial-level performance (TCN)",
    #     fontsize=GRAPHICS["suptitle_fontsize"],
    # )

    panel_config = [
        ("IC", "f1", "IC - F1 score", "Walking speed (m/s)", "F1 score", (0.7, 1.0)),
        ("IC", "mae", "IC - MAE", "Walking speed (m/s)", "MAE (s)", None),
        ("IC", "accuracy", "IC - Laterality accuracy", "Walking speed (m/s)", "Left-Right Accuracy", (-0.05, 1.05)),
        ("FC", "f1", "FC - F1 score", "Walking speed (m/s)", "F1 score", (0.7, 1.0)),
        ("FC", "mae", "FC - MAE", "Walking speed (m/s)", "MAE (s)", None),
        ("FC", "accuracy", "FC - Laterality accuracy", "Walking speed (m/s)", "Left-Right Accuracy", (-0.05, 1.05)),
    ]

    results = []

    for ax, (event_type, metric_col, title_prefix, x_label, y_label, y_limits) in zip(axes.flatten(), panel_config):
        df_panel = df_cohort[df_cohort["event_type"] == event_type].copy()

        result = create_scatter_panel(
            ax=ax,
            df=df_panel,
            x_col="walking_speed_mps",
            y_col=metric_col,
            title_prefix=title_prefix,
            x_label=x_label,
            y_label=y_label,
            y_limits=y_limits,
        )
        result["cohort"] = cohort_name
        result["event_type"] = event_type
        result["metric"] = metric_col
        results.append(result)

    plt.subplots_adjust(wspace=GRAPHICS["wspace"], hspace=GRAPHICS["hspace"])
    fig.savefig(output_png, dpi=GRAPHICS["figure_dpi"], bbox_inches="tight")
    fig.savefig(output_pdf, dpi=GRAPHICS["figure_dpi"], bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(results).to_csv(output_csv, index=False)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    print("Loading input files...")
    gait_df = load_gait_csv(GAIT_CSV)
    laterality_df = load_laterality_csv(LATERALITY_CSV)
    step_df = load_step_data_excel(STEP_DATA_XLSX)

    print("Filtering TCN only...")
    gait_df = gait_df[gait_df["algo"] == ALGORITHM_TO_ANALYZE].copy()
    laterality_df = laterality_df[laterality_df["algo"] == ALGORITHM_TO_ANALYZE].copy()

    print("Keeping IC and FC only...")
    gait_df = gait_df[gait_df["event_type"].isin(EVENT_TYPES)].copy()
    laterality_df = laterality_df[laterality_df["event_type"].isin(EVENT_TYPES)].copy()

    print("Merging gait and laterality trial-level tables...")
    merged_df = merge_trial_metrics(gait_df, laterality_df)
    print("Applying preliminary trial filters...")
    merged_df = apply_trial_filters(
        merged_df,
        timepoint_filter=TIMEPOINT_FILTER,
        task_filter=TASK_FILTER,
    )

    print(f"Trials remaining after filters: {len(merged_df)}")
    if merged_df.empty:
        raise RuntimeError("No trials left after applying timepoint/task filters.")
    print("Attaching walking speed from Paolo_step_data.xlsx...")
    analysis_df = attach_walking_speed(merged_df, step_df)

    analysis_df.to_csv(OUTPUT_DIR / "merged_trial_level_with_walking_speed.csv", index=False)

    print("\nWalking-speed attachment check:")
    debug_cols = [
        "filename",
        "cohort",
        "event_type",
        "first_name",
        "walktask",
        "walking_speed_mps",
        "n_steps",
    ]
    print(analysis_df[debug_cols].head(20))

    missing_speed = analysis_df["walking_speed_mps"].isna().sum()
    print(f"\nTrials with missing walking speed: {missing_speed} / {len(analysis_df)}")

    for cohort_name in ["Control", "PD"]:
        df_cohort = analysis_df[analysis_df["cohort"] == cohort_name].copy()

        if df_cohort.empty:
            print(f"[SKIP] No trials found for cohort: {cohort_name}")
            continue

        cohort_out_dir = OUTPUT_DIR / cohort_name
        ensure_dir(cohort_out_dir)

        df_cohort.to_csv(cohort_out_dir / f"{cohort_name.lower()}_{TIMEPOINT_FILTER}_{TASK_FILTER}_trials_used.csv", index=False)

        output_png = cohort_out_dir / f"{cohort_name.lower()}_{TIMEPOINT_FILTER}_{TASK_FILTER}_walking_speed_vs_performance_tcn.png"
        output_pdf = cohort_out_dir / f"{cohort_name.lower()}_{TIMEPOINT_FILTER}_{TASK_FILTER}_walking_speed_vs_performance_tcn.pdf"
        output_csv = cohort_out_dir / f"{cohort_name.lower()}_{TIMEPOINT_FILTER}_{TASK_FILTER}_walking_speed_correlations_tcn.csv"

        create_cohort_figure(
            df_cohort=df_cohort,
            cohort_name=cohort_name,
            output_png=output_png,
            output_pdf=output_pdf,
            output_csv=output_csv,
        )

        print(f"[SAVED] {cohort_name}")
        print(f"        {output_png}")
        print(f"        {output_pdf}")
        print(f"        {output_csv}")

    print("\nAll analyses completed.")
    print(f"Results saved under: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()