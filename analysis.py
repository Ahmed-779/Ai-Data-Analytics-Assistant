"""
Dataset analysis module for the AI Data Analyst Assistant.
Provides functions to load, summarize, and analyze CSV datasets.
"""

import pandas as pd
from typing import Optional, Tuple


def load_dataset(file) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Load a CSV file into a Pandas DataFrame.
    Handles encoding errors and invalid file uploads.

    Args:
        file: File-like object from Streamlit file uploader

    Returns:
        Tuple of (DataFrame, None) on success, or (None, error_message) on failure
    """
    if file is None:
        return None, "No file uploaded."

    if not file.name.lower().endswith(".csv"):
        return None, "Please upload a .csv file."

    try:
        # Try common encodings if default fails
        for encoding in ["utf-8", "latin-1", "iso-8859-1", "cp1252"]:
            try:
                file.seek(0)
                df = pd.read_csv(file, encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            return None, "Could not decode file. Try saving with UTF-8 encoding."

        if df.empty:
            return None, "The uploaded file is empty."

        return df, None

    except pd.errors.EmptyDataError:
        return None, "The uploaded file appears to be empty."
    except Exception as e:
        return None, f"Error loading file: {str(e)}"


def get_dataset_summary(df: pd.DataFrame) -> dict:
    """
    Compute and return a summary of the dataset.

    Args:
        df: Pandas DataFrame

    Returns:
        Dictionary with rows, columns, column names, dtypes, missing counts
    """
    missing = df.isnull().sum()
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": missing.to_dict(),
        "missing_per_column": missing.to_dict(),
    }


def get_column_types(df: pd.DataFrame) -> dict:
    """
    Separate columns into numeric and categorical.

    Numeric: pd.api.types.is_numeric_dtype()
    Categorical: object, string, category, and other non-numeric types

    Args:
        df: Pandas DataFrame

    Returns:
        Dictionary with 'numeric_cols' and 'categorical_cols' lists
    """
    numeric_cols = []
    categorical_cols = []

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    return {
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
    }


def get_numeric_stats(df: pd.DataFrame, numeric_cols: list) -> dict:
    """
    Compute descriptive statistics for numeric columns.

    Args:
        df: Pandas DataFrame
        numeric_cols: List of numeric column names

    Returns:
        Dictionary with stats per column (mean, std, min, max, quartiles)
    """
    if not numeric_cols:
        return {}

    stats_df = df[numeric_cols].describe(include="all")
    result = {}

    for col in numeric_cols:
        col_data = df[col].dropna()
        if len(col_data) == 0:
            result[col] = {"mean": None, "std": None, "min": None, "max": None}
            continue

        result[col] = {
            "mean": float(col_data.mean()) if col_data.dtype != "object" else None,
            "std": float(col_data.std()) if col_data.dtype != "object" else None,
            "min": float(col_data.min()) if col_data.dtype != "object" else None,
            "max": float(col_data.max()) if col_data.dtype != "object" else None,
            "median": float(col_data.median()) if col_data.dtype != "object" else None,
            "q25": float(col_data.quantile(0.25)) if col_data.dtype != "object" else None,
            "q75": float(col_data.quantile(0.75)) if col_data.dtype != "object" else None,
        }

    return result


def get_categorical_top_values(df: pd.DataFrame, categorical_cols: list, top_n: int = 10) -> dict:
    """
    Get value counts for each categorical column (top N values).

    Args:
        df: Pandas DataFrame
        categorical_cols: List of categorical column names
        top_n: Number of top values to return per column

    Returns:
        Dictionary mapping column name to list of (value, count) tuples
    """
    result = {}

    for col in categorical_cols:
        value_counts = df[col].value_counts().head(top_n)
        result[col] = value_counts.to_dict()

    return result
