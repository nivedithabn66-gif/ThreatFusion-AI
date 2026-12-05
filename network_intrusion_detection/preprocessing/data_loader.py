"""Data loader for CIC-IDS2017 CSV files with schema validation and memory optimization."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import RAW_DATA_DIR, TARGET_COL

logger = logging.getLogger(__name__)


def standardize_column_names(columns: List[str]) -> List[str]:
    """Strip leading/trailing whitespace and collapse internal multi-spaces in column names."""
    return [re.sub(r"\s+", " ", str(col).strip()) for col in columns]


def clean_label_string(series: pd.Series) -> pd.Series:
    """Standardize target label strings, fixing known cp1252/UTF-8 replacement dash artifacts."""
    cleaned = series.astype(str).str.strip()
    # CIC-IDS2017 WebAttack CSV uses Windows-1252 en-dash (\x96) which reads as \ufffd in UTF-8
    cleaned = cleaned.str.replace("\ufffd", "-", regex=False)
    cleaned = cleaned.str.replace("\x96", "-", regex=False)
    cleaned = cleaned.str.replace(r"\s+-\s+", " - ", regex=True)
    cleaned = cleaned.str.replace(r"\s+", " ", regex=True).str.strip()
    return cleaned


def extract_capture_day(filename: str) -> str:
    """Extract the capture day/session identifier from a CIC-IDS2017 filename."""
    stem = Path(filename).stem
    day_prefix = stem.split("-")[0].split(".")[0].capitalize()
    return day_prefix


def validate_csv_schemas(csv_files: List[Path], target_col: str = TARGET_COL) -> Tuple[List[Path], Dict[str, List[str]]]:
    """Validate that CSV files share a compatible schema and contain the target column.

    Returns:
        (compatible_files, schema_report)
    """
    if not csv_files:
        raise FileNotFoundError("No CSV files provided for schema validation.")

    schemas: Dict[str, List[str]] = {}
    for file_path in csv_files:
        header_df = pd.read_csv(file_path, nrows=0, encoding="utf-8", encoding_errors="replace")
        cols = standardize_column_names(list(header_df.columns))
        schemas[file_path.name] = cols

    # Use the first file with the target column as reference schema
    reference_cols: Optional[List[str]] = None
    compatible: List[Path] = []
    for file_path in csv_files:
        cols = schemas[file_path.name]
        if target_col not in cols:
            logger.warning("Skipping %s: missing target column '%s'.", file_path.name, target_col)
            continue
        if reference_cols is None:
            reference_cols = cols
            compatible.append(file_path)
        elif set(cols) == set(reference_cols) and len(cols) == len(reference_cols):
            compatible.append(file_path)
        else:
            diff = set(cols) ^ set(reference_cols)
            logger.warning("Skipping %s: schema mismatch with reference (%s).", file_path.name, diff)

    if not compatible:
        raise ValueError("No compatible CSV files found after schema validation.")

    return compatible, schemas


def optimize_dataframe_dtypes(df: pd.DataFrame, target_col: str = TARGET_COL) -> pd.DataFrame:
    """Downcast numeric columns to float32/int32 where safe to reduce memory footprint."""
    for col in df.columns:
        if col == target_col or col in ("source_file", "capture_day"):
            continue
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].astype(np.float32)
        elif pd.api.types.is_integer_dtype(df[col]):
            c_min, c_max = df[col].min(), df[col].max()
            if c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
                df[col] = df[col].astype(np.int32)
            else:
                df[col] = df[col].astype(np.float32)
    return df


def load_cicids2017_dataset(
    raw_dir: Path | str = RAW_DATA_DIR,
    csv_files: Optional[List[Path]] = None,
    nrows_per_file: Optional[int] = None,
    include_source_metadata: bool = False,
    optimize_memory: bool = True,
) -> pd.DataFrame:
    """Load and combine compatible CIC-IDS2017 CSV files from raw_dir.

    Args:
        raw_dir: Directory containing CIC-IDS2017 CSV files.
        csv_files: Optional explicit list of CSV paths.
        nrows_per_file: Optional row cap per file (useful for unit tests / quick checks).
        include_source_metadata: If True, adds 'source_file' and 'capture_day' columns.
        optimize_memory: If True, downcasts numeric types to 32-bit.

    Returns:
        Combined DataFrame with standardized column names and cleaned target labels.
    """
    raw_path = Path(raw_dir)
    if csv_files is None:
        if not raw_path.exists():
            raise FileNotFoundError(
                f"Raw dataset directory not found: {raw_path}. "
                "Please place CIC-IDS2017 CSV files in datasets/raw/."
            )
        csv_files = sorted(raw_path.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {raw_path}. "
            "Download CIC-IDS2017 MachineLearningCVE CSVs from https://www.unb.ca/cic/datasets/ids-2017.html "
            "and place them in datasets/raw/."
        )

    compatible_files, _ = validate_csv_schemas(csv_files, target_col=TARGET_COL)
    reference_cols: Optional[List[str]] = None
    frames: List[pd.DataFrame] = []

    for file_path in compatible_files:
        df = pd.read_csv(
            file_path,
            nrows=nrows_per_file,
            low_memory=False,
            encoding="utf-8",
            encoding_errors="replace",
        )
        df.columns = standardize_column_names(list(df.columns))
        if reference_cols is None:
            reference_cols = list(df.columns)
        else:
            df = df[reference_cols]

        df[TARGET_COL] = clean_label_string(df[TARGET_COL])

        if include_source_metadata:
            df["source_file"] = file_path.name
            df["capture_day"] = extract_capture_day(file_path.name)

        if optimize_memory:
            df = optimize_dataframe_dtypes(df, target_col=TARGET_COL)

        frames.append(df)
        logger.info("Loaded %s: %d rows, %d cols", file_path.name, len(df), df.shape[1])

    combined = pd.concat(frames, ignore_index=True)
    return combined
