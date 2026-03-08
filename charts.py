"""
Visualization module for the AI Data Analyst Assistant.
Generates histograms, bar charts, and correlation heatmaps using Plotly.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Optional


def create_histogram(df: pd.DataFrame, column: str) -> go.Figure:
    """
    Create a histogram for a numeric column.

    Args:
        df: Pandas DataFrame
        column: Name of the numeric column

    Returns:
        Plotly figure object
    """
    fig = px.histogram(
        df,
        x=column,
        nbins=min(50, max(10, len(df[column].dropna().unique()) // 2)),
        title=f"Distribution of {column}",
        labels={column: column},
    )
    fig.update_layout(
        showlegend=False,
        margin=dict(t=50, b=50, l=50, r=50),
        height=350,
    )
    return fig


def create_bar_chart(value_counts: pd.Series, column: str) -> go.Figure:
    """
    Create a bar chart for categorical value counts.

    Args:
        value_counts: Series of value counts (from df[col].value_counts())
        column: Name of the categorical column

    Returns:
        Plotly figure object
    """
    df_bar = value_counts.reset_index()
    df_bar.columns = ["value", "count"]

    fig = px.bar(
        df_bar,
        x="value",
        y="count",
        title=f"Value counts for {column}",
        labels={"value": column, "count": "Count"},
    )
    fig.update_layout(
        xaxis_tickangle=-45,
        margin=dict(t=50, b=80, l=50, r=50),
        height=350,
    )
    return fig


def create_correlation_heatmap(df: pd.DataFrame, numeric_cols: list) -> Optional[go.Figure]:
    """
    Create a correlation heatmap for numeric columns.

    Args:
        df: Pandas DataFrame
        numeric_cols: List of numeric column names

    Returns:
        Plotly figure object, or None if fewer than 2 numeric columns
    """
    if len(numeric_cols) < 2:
        return None

    corr_matrix = df[numeric_cols].corr()

    fig = go.Figure(
        data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns.tolist(),
            y=corr_matrix.index.tolist(),
            colorscale="RdBu",
            zmid=0,
            zmin=-1,
            zmax=1,
            text=corr_matrix.round(2).values,
            texttemplate="%{text}",
            textfont={"size": 10},
            hoverongaps=False,
        )
    )

    fig.update_layout(
        title="Correlation Heatmap (Numeric Columns)",
        margin=dict(t=50, b=80, l=80, r=50),
        height=400,
        xaxis=dict(tickangle=-45),
    )

    return fig
