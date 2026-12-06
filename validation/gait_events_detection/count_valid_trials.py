from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parents[0]
METRICS_CSV = ROOT / "results" / "_analysis_plots" / "per_trial_metrics_ss_optimized.csv"


# ============================================================
# Config
# ============================================================

FILENAME_RE = re.compile(
    r"^\d{8}-\d{6}-(?P<subject>ING[CP]\d+)(?P<timepoint>F[234])_(?P<task>SC|SI)\.h5$",
    re.IGNORECASE,
)

EXCLUDE_LIST = [
    "INGC106F2_SI",
    "INGC123F2_SI",
    "INGC129F2_SI",
    "INGC129F2_SC",
    "INGC191F2_SI",
    "INGC191F2_SC",
    "INGP069F2_SI",
    "INGP083F2_SI",
    "INGP083F2_SC",
    "INGC144F3_SI",
    "INGC144F3_SC",
    "INGC108F4_SI",
    "INGC108F4_SC",
    "INGC115F4_SI",
    "INGC115F4_SC",
    "INGC125F4_SI",
    "INGC125F4_SC",
    "INGC157F4_SI",
    "INGC157F4_SC",
    "INGP042F4_SC",
    "INGP052F4_SI",
    "INGP055F4_SI",
]


# ============================================================
# Helpers
# ============================================================

def parse_filename(filename: str) -> dict[str, str | None]:
    name = Path(filename).name
    match = FILENAME_RE.match(name)

    if not match:
        return {
            "subject_base": None,
            "recording_id": None,
            "cohort_from_filename": None,
            "timepoint": None,
            "task": None,
        }

    subject_base = match.group("subject").upper()
    timepoint = match.group("timepoint").upper()
    task = match.group("task").upper()
    cohort = "C" if subject_base.startswith("INGC") else "P"

    return {
        "subject_base": subject_base,
        "recording_id": f"{subject_base}{timepoint}_{task}",
        "cohort_from_filename": cohort,
        "timepoint": timepoint,
        "task": task,
    }


def is_excluded(filename: str) -> bool:
    """
    Return True if the filename belongs to an excluded recording.
    """
    return any(excluded in filename for excluded in EXCLUDE_LIST)


# ============================================================
# Main
# ============================================================

def main() -> None:
    if not METRICS_CSV.exists():
        raise FileNotFoundError(f"Metrics CSV not found: {METRICS_CSV}")

    df = pd.read_csv(METRICS_CSV)
    df.columns = [c.strip() for c in df.columns]

    if "filename" not in df.columns:
        raise ValueError("The CSV must contain a 'filename' column.")

    df["filename"] = df["filename"].astype(str).str.strip()

    # Remove excluded recordings
    df = df[~df["filename"].apply(is_excluded)].copy()

    # Parse filename information
    parsed = df["filename"].apply(parse_filename).apply(pd.Series)
    df = pd.concat([df, parsed], axis=1)
    df = df.loc[:, ~df.columns.duplicated()].copy()
    df = df.dropna(subset=["subject_base", "recording_id", "cohort_from_filename"]).copy()

    valid_recordings = (
        df[["cohort_from_filename", "subject_base", "recording_id"]]
        .drop_duplicates()
        .rename(columns={"cohort_from_filename": "cohort"})
    )
    print("\nValid subjects and trials by cohort")
    print("===================================")

    for cohort in ["C", "P"]:
        sub = valid_recordings[valid_recordings["cohort"] == cohort].copy()

        n_subjects = sub["subject_base"].nunique()
        n_trials = sub["recording_id"].nunique()

        cohort_name = "Controls" if cohort == "C" else "Parkinson"

        print(f"\n{cohort_name} ({cohort})")
        print(f"  Unique valid subjects: {n_subjects}")
        print(f"  Unique valid trials:   {n_trials}")

    print("\nOverall")
    print(f"  Unique valid subjects: {valid_recordings['subject_base'].nunique()}")
    print(f"  Unique valid trials:   {valid_recordings['recording_id'].nunique()}")


if __name__ == "__main__":
    main()