
# example_single_trial_compare_all_algorithms_with_matching.py

from __future__ import annotations

import os

# Force CPU execution (before importing TensorFlow or PyTorch)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

from src.headwalk.gait_events_detection import (
    GedFang,
    GedHwang,
    GedJarchi,
    GedDiaoComplete,
    GedSeifer,
    GedTomc,
    GedTcn,
    GedFawden,
    GedJiang,
    GedCnn,
    GedTransformer,
)

from src.headwalk.gait_events_detection import (
    get_all_h5_files,
    preprocess_trial_data,
    match_and_validate,
)


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
EXCEL_PATH = DATA_DIR / "Paolo_step_data.xlsx"

RESULTS_DIR = ROOT / "validation" / "gait_events_detection" / "results" / "computational_performance"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FS = 128.0
TOL = 0.25
EXCLUDE: list[str] = []

# Trial selection
TRIAL_NAME = "INGP083F2_SI"

# Computational benchmarking settings
N_WARMUP = 5
N_REPETITIONS = 10

# Algorithm instances
ALGS: Dict[str, object] = {
    "Fang": GedFang(),
    "Hwang": GedHwang(),
    "Jarchi": GedJarchi(),
    "DiaoIMF": GedDiaoComplete(),
    "Tomc": GedTomc(),
    "TCN": GedTcn(),
    "CNN": GedCnn(),
    "Seifer": GedSeifer(),
    "Fawden": GedFawden(),
    "Jiang": GedJiang(),
    "Transformer": GedTransformer(),
}


# =============================================================================
# 2. EVENT EXTRACTION
# =============================================================================

def _safe_get_pred_events(
    alg,
    fs: float,
    event_type: str
) -> Tuple[np.ndarray, np.ndarray]:

    """
    Return predicted event times (seconds) and laterality.

    If the algorithm does not provide laterality,
    assign 'U' (unknown).
    """

    event_type = event_type.upper()

    if event_type not in {"IC", "FC"}:
        raise ValueError("event_type must be 'IC' or 'FC'")

    if event_type == "IC":
        lst = getattr(alg, "ic_list_", None)
        side = getattr(alg, "ic_side_", None)
        col = "ic"

    else:
        lst = getattr(alg, "fc_list_", None)
        side = getattr(alg, "fc_side_", None)
        col = "fc"

    if lst is None or len(lst) == 0 or col not in lst.columns:
        return np.array([], dtype=float), np.array([], dtype=str)

    samples = lst[col].to_numpy(dtype=int)
    times = samples / float(fs)

    if side is not None and len(side) == len(samples):
        sides = np.asarray(
            pd.Series(side).astype(str).str.upper().to_numpy(),
            dtype=str
        )
    else:
        sides = np.asarray(["U"] * len(samples), dtype=str)

    return times, sides


# =============================================================================
# 3. GAIT EVENT DETECTION METRICS
# =============================================================================

def _compute_trial_metrics(
    matches_df: pd.DataFrame
) -> Dict[str, float]:

    """
    Compute trial-level gait event detection metrics.
    """

    status = matches_df["status"].astype(str).str.upper()

    tp = int((status == "TP").sum())
    fp = int((status == "FP").sum())
    fn = int((status == "FN").sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    denom = 2 * tp + fp + fn
    f1 = 2 * tp / denom if denom > 0 else 0.0

    mae = float(
        matches_df.loc[status == "TP", "diff"].abs().mean()
    )

    missed_pct = (
        fn / (tp + fn) * 100.0
        if (tp + fn) > 0 else np.nan
    )

    extra_pct = (
        fp / (tp + fn) * 100.0
        if (tp + fn) > 0 else np.nan
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "MAE": float(mae) if np.isfinite(mae) else np.nan,
        "Missed%": float(missed_pct),
        "Extra%": float(extra_pct),
    }


# =============================================================================
# 4. COMPUTATIONAL BENCHMARKING
# =============================================================================

def benchmark_algorithm(
    alg,
    df_imu: pd.DataFrame,
    fs: float,
    n_warmup: int = N_WARMUP,
    n_repetitions: int = N_REPETITIONS,
) -> Dict[str, float]:

    """
    Benchmark the execution time of a gait event detector.

    Includes:
        - Algorithm-specific preprocessing
        - Gait event detection / model inference
        - Algorithm-specific post-processing

    Excludes:
        - Common preprocessing
        - Data loading
        - Reference event matching
        - Performance metric calculation
        - Plotting
        - Input dataframe copying
    """

    signal_duration_s = len(df_imu) / fs

    if signal_duration_s <= 0:
        raise ValueError("Empty input signal.")

    # -------------------------------------------------------------------------
    # Warm-up executions
    # -------------------------------------------------------------------------

    for _ in range(n_warmup):

        input_data = df_imu.copy(deep=True)

        alg.detect(
            input_data,
            sampling_rate_hz=fs,
            plot_debug=False
        )

    # -------------------------------------------------------------------------
    # Timed executions
    # -------------------------------------------------------------------------

    execution_times_s = []

    for _ in range(n_repetitions):

        # Copy input outside the timed section
        input_data = df_imu.copy(deep=True)

        start_time = time.perf_counter()

        alg.detect(
            input_data,
            sampling_rate_hz=fs,
            plot_debug=False
        )

        end_time = time.perf_counter()

        execution_times_s.append(end_time - start_time)

    execution_times_s = np.asarray(execution_times_s)

    # Convert execution times to milliseconds
    execution_times_ms = execution_times_s * 1000.0

    # -------------------------------------------------------------------------
    # Runtime statistics
    # -------------------------------------------------------------------------

    median_runtime_ms = np.median(execution_times_ms)
    mean_runtime_ms = np.mean(execution_times_ms)

    q1_ms = np.percentile(execution_times_ms, 25)
    q3_ms = np.percentile(execution_times_ms, 75)

    iqr_ms = q3_ms - q1_ms

    std_runtime_ms = np.std(execution_times_ms, ddof=1) \
        if n_repetitions > 1 else 0.0

    # Normalised runtime (ms per second of signal)
    normalised_runtime = median_runtime_ms / signal_duration_s

    # Real-time factor (dimensionless)
    rtf = (median_runtime_ms / 1000.0) / signal_duration_s

    return {
        "Signal duration (s)": signal_duration_s,
        "Runtime median (ms)": median_runtime_ms,
        "Runtime mean (ms)": mean_runtime_ms,
        "Runtime SD (ms)": std_runtime_ms,
        "Runtime Q1 (ms)": q1_ms,
        "Runtime Q3 (ms)": q3_ms,
        "Runtime IQR (ms)": iqr_ms,
        "Normalised runtime (ms/s)": normalised_runtime,
        "RTF": rtf,
        "N repetitions": n_repetitions,
    }


# =============================================================================
# 5. EXTRACT MATCHED AND UNMATCHED EVENTS
# =============================================================================

def _extract_pred_points_from_matches(
    matches_df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray]:

    """
    Extract matched and unmatched predicted event times.
    """

    if matches_df.empty:
        return np.array([]), np.array([])

    df = matches_df.copy()

    tp = df[df["status"].astype(str).str.upper() == "TP"]
    fp = df[df["status"].astype(str).str.upper() == "FP"]

    matched = pd.to_numeric(
        tp["time_pred"],
        errors="coerce"
    ).to_numpy(dtype=float)

    unmatched = pd.to_numeric(
        fp["time_pred"],
        errors="coerce"
    ).to_numpy(dtype=float)

    matched = matched[
        np.isfinite(matched) & (matched >= 0)
    ]

    unmatched = unmatched[
        np.isfinite(unmatched) & (unmatched >= 0)
    ]

    return matched, unmatched


# =============================================================================
# 6. GAIT EVENT DETECTION PLOT
# =============================================================================

def plot_single_trial_ic_with_matching(
    *,
    time_s: np.ndarray,
    acc_is: np.ndarray,
    ref_df: pd.DataFrame,
    per_algo_matches_ic: Dict[str, pd.DataFrame],
    per_algo_metrics_ic: Dict[str, Dict[str, float]],
    title: str,
) -> None:

    """
    Plot vertical acceleration and reference / estimated ICs.

    Triangles: matched events (TP)
    Circles: unmatched events (FP)
    Dashed lines: reference events
    """

    if "IC" not in ref_df.columns:
        raise ValueError("ref_df must contain column 'IC'.")

    ref_ic_times = pd.to_numeric(
        ref_df["IC"],
        errors="coerce"
    ).dropna().to_numpy(dtype=float)

    fig, ax = plt.subplots(
        1, 1,
        figsize=(18, 7),
        facecolor="white"
    )

    ax.plot(
        time_s,
        acc_is,
        linewidth=3.0,
        alpha=0.85,
        color="black",
        label="Vertical acceleration"
    )

    # Reference ICs
    for i, t in enumerate(ref_ic_times):

        ax.axvline(
            t,
            linestyle="--",
            linewidth=2.0,
            alpha=0.6,
            color="tab:gray",
            label="Reference IC" if i == 0 else None,
        )

    # Algorithm marker positions
    y_min = float(np.nanmin(acc_is))
    y_max = float(np.nanmax(acc_is))

    span = y_max - y_min

    if not np.isfinite(span) or span <= 0:
        span = 1.0

    base_y = y_max + 0.08 * span
    step_y = 0.07 * span

    cmap = plt.get_cmap("tab20")
    algo_names = list(per_algo_matches_ic.keys())

    for k, name in enumerate(algo_names):

        matches_df = per_algo_matches_ic[name]

        matched_t, unmatched_t = (
            _extract_pred_points_from_matches(matches_df)
        )

        y_level = base_y + k * step_y
        color = cmap(k % 20)

        # Matched events
        if len(matched_t) > 0:

            ax.scatter(
                matched_t,
                np.full_like(matched_t, y_level),
                marker="^",
                s=100,
                color=color,
                edgecolors="none",
                alpha=0.95,
                label=f"{name} (TP)"
            )

        # Unmatched events
        if len(unmatched_t) > 0:

            ax.scatter(
                unmatched_t,
                np.full_like(unmatched_t, y_level),
                marker="o",
                s=100,
                facecolors="none",
                edgecolors=color,
                linewidths=1.5,
                alpha=0.95,
                label=f"{name} (FP)" if k == 0 else None,
            )

        # Performance metrics
        m = per_algo_metrics_ic.get(name, {})

        txt = (
            f"{name}: "
            f"F1={m.get('F1', np.nan):.2f}, "
            f"MAE={m.get('MAE', np.nan):.3f}s"
        )

        ax.text(
            time_s[0],
            y_level,
            txt,
            fontsize=9,
            va="center",
            ha="left",
            color=color,
        )

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Vertical acceleration")
    ax.grid(True, alpha=0.25)

    ax.set_ylim(
        y_min - 0.1 * span,
        base_y + max(1, len(algo_names)) * step_y + 0.12 * span
    )

    ax.legend(
        loc="upper right",
        frameon=False,
        fontsize="large"
    )

    plt.tight_layout()
    plt.show()


# =============================================================================
# 7. MAIN
# =============================================================================

def main() -> None:

    # -------------------------------------------------------------------------
    # Load database
    # -------------------------------------------------------------------------

    print("Loading database...")

    db = pd.read_excel(EXCEL_PATH)

    files = get_all_h5_files(DATA_DIR, EXCLUDE)

    if not files:
        raise FileNotFoundError(
            f"No .h5 files found under: {DATA_DIR}"
        )

    # -------------------------------------------------------------------------
    # Select walking trial
    # -------------------------------------------------------------------------

    candidates = [
        f for f in files
        if TRIAL_NAME in f.name
    ]

    if len(candidates) == 0:

        raise ValueError(
            f"No trial filename contains substring: {TRIAL_NAME}"
        )

    if len(candidates) > 1:

        print("Multiple trials match. Using the first one:")

        for f in candidates:
            print(" -", f.name)

    trial_path = candidates[0]

    print(f"\nSelected trial: {trial_path.name}")

    # -------------------------------------------------------------------------
    # Common preprocessing
    # -------------------------------------------------------------------------

    df_imu, ref_df, time_rs = preprocess_trial_data(
        trial_path,
        db,
        FS
    )

    if "acc_is" not in df_imu.columns:
        raise ValueError("df_imu must contain column 'acc_is'.")

    acc_is = df_imu["acc_is"].to_numpy(dtype=float)

    signal_duration_s = len(df_imu) / FS

    print(f"Sampling frequency: {FS:.1f} Hz")
    print(f"Number of samples: {len(df_imu)}")
    print(f"Signal duration: {signal_duration_s:.3f} s")
    print(f"Warm-up executions: {N_WARMUP}")
    print(f"Timed executions: {N_REPETITIONS}")

    # -------------------------------------------------------------------------
    # Initialise result containers
    # -------------------------------------------------------------------------

    per_algo_matches_ic: Dict[str, pd.DataFrame] = {}
    per_algo_metrics_ic: Dict[str, Dict[str, float]] = {}

    runtime_results = []

    # -------------------------------------------------------------------------
    # Run all algorithms
    # -------------------------------------------------------------------------

    for name, alg in ALGS.items():

        print("\n" + "=" * 70)
        print(f"ALGORITHM: {name}")
        print("=" * 70)

        try:

            # -------------------------------------------------------------
            # Computational benchmarking
            # -------------------------------------------------------------

            runtime_metrics = benchmark_algorithm(
                alg=alg,
                df_imu=df_imu,
                fs=FS,
                n_warmup=N_WARMUP,
                n_repetitions=N_REPETITIONS,
            )

            runtime_results.append({
                "Algorithm": name,
                **runtime_metrics
            })

            print(
                f"Median runtime: "
                f"{runtime_metrics['Runtime median (ms)']:.3f} ms"
            )

            print(
                f"Runtime IQR: "
                f"{runtime_metrics['Runtime IQR (ms)']:.3f} ms"
            )

            print(
                f"Normalised runtime: "
                f"{runtime_metrics['Normalised runtime (ms/s)']:.3f} ms/s"
            )

            print(
                f"Real-time factor: "
                f"{runtime_metrics['RTF']:.6f}"
            )

            # -------------------------------------------------------------
            # Extract ICs from the last execution
            # -------------------------------------------------------------

            p_ic_t, p_ic_s = _safe_get_pred_events(
                alg,
                FS,
                "IC"
            )

            # -------------------------------------------------------------
            # Reference event matching
            # -------------------------------------------------------------

            m_ic = match_and_validate(
                p_ic_t,
                p_ic_s,
                ref_df,
                "IC",
                TOL
            )

            m_ic["filename"] = trial_path.name

            per_algo_matches_ic[name] = m_ic

            per_algo_metrics_ic[name] = (
                _compute_trial_metrics(m_ic)
            )

            met = per_algo_metrics_ic[name]

            print(
                f"IC detection: "
                f"F1={met['F1']:.3f} | "
                f"MAE={met['MAE']:.4f} s | "
                f"TP={met['TP']} | "
                f"FP={met['FP']} | "
                f"FN={met['FN']}"
            )

        except Exception as e:

            print(f"{name:14s} -> ERROR: {e}")

            per_algo_matches_ic[name] = pd.DataFrame()

            per_algo_metrics_ic[name] = {
                "F1": np.nan,
                "MAE": np.nan,
                "TP": 0,
                "FP": 0,
                "FN": 0
            }

    # -------------------------------------------------------------------------
    # Computational performance summary
    # -------------------------------------------------------------------------

    if runtime_results:

        runtime_df = pd.DataFrame(runtime_results)

        runtime_df = runtime_df.sort_values(
            by="Normalised runtime (ms/s)",
            ascending=True
        ).reset_index(drop=True)

        runtime_df.index = runtime_df.index + 1
        runtime_df.index.name = "Rank"

        # Add gait event detection performance
        runtime_df["IC F1-score (%)"] = runtime_df["Algorithm"].map(
            lambda name: (
                per_algo_metrics_ic[name]["F1"] * 100
            )
        )

        runtime_df["IC MAE (s)"] = runtime_df["Algorithm"].map(
            lambda name: per_algo_metrics_ic[name]["MAE"]
        )

        # Compact table for console output
        summary_columns = [
            "Algorithm",
            "Runtime median (ms)",
            "Runtime IQR (ms)",
            "Normalised runtime (ms/s)",
            "RTF",
            "IC F1-score (%)",
            "IC MAE (s)"
        ]

        summary_df = runtime_df[summary_columns]

        print("\n" + "=" * 130)
        print("COMPUTATIONAL PERFORMANCE SUMMARY")
        print("=" * 130)

        print(
            summary_df.to_string(
                float_format=lambda x: f"{x:.4f}"
            )
        )

        # ---------------------------------------------------------------------
        # Export complete results
        # ---------------------------------------------------------------------

        output_path = (
            RESULTS_DIR /
            f"{trial_path.stem}_computational_performance.csv"
        )

        runtime_df.to_csv(
            output_path,
            index=True
        )

        print(f"\nResults saved to: {output_path}")

    else:

        print("\nNo successful runtime measurements.")

    # -------------------------------------------------------------------------
    # Plot gait event detection results
    # -------------------------------------------------------------------------

    plot_single_trial_ic_with_matching(
        time_s=time_rs,
        acc_is=acc_is,
        ref_df=ref_df,
        per_algo_matches_ic=per_algo_matches_ic,
        per_algo_metrics_ic=per_algo_metrics_ic,
        title=(
            f"Single-trial IC comparison with matching — "
            f"{trial_path.name} (tol={TOL}s)"
        ),
    )


if __name__ == "__main__":
    main()
