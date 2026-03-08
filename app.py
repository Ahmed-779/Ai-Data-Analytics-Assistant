"""
AI Data Analyst Assistant - Streamlit Application
Main UI for CSV upload, dataset analysis, visualizations, and AI insights.
"""

import streamlit as st
import pandas as pd

from analysis import (
    load_dataset,
    get_dataset_summary,
    get_column_types,
    get_numeric_stats,
    get_categorical_top_values,
)
from charts import create_histogram, create_bar_chart, create_correlation_heatmap
from ai_insights import generate_insights

# Page config
st.set_page_config(page_title="AI Data Analyst Assistant", page_icon="📊", layout="wide")

st.title("📊 AI Data Analyst Assistant")
st.markdown("Upload a CSV file to analyze your dataset, view visualizations, and get AI-generated insights.")

# File upload
uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"], help="Select a .csv file to analyze")

if uploaded_file is not None:
    # Load dataset
    df, error = load_dataset(uploaded_file)

    if error:
        st.error(error)
        st.stop()

    # Store in session state for use across reruns
    if "df" not in st.session_state or st.session_state.get("file_name") != uploaded_file.name:
        st.session_state["df"] = df
        st.session_state["file_name"] = uploaded_file.name

    df = st.session_state["df"]

    # Compute analysis
    summary = get_dataset_summary(df)
    column_types = get_column_types(df)
    numeric_cols = column_types["numeric_cols"]
    categorical_cols = column_types["categorical_cols"]
    numeric_stats = get_numeric_stats(df, numeric_cols)
    categorical_top = get_categorical_top_values(df, categorical_cols, top_n=10)

    # --- Dataset Summary Section ---
    st.subheader("Dataset Summary")
    with st.expander("View full summary", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Rows", summary["rows"])
        with col2:
            st.metric("Columns", summary["columns"])
        with col3:
            total_missing = sum(summary["missing_values"].values())
            st.metric("Total Missing Values", total_missing)

        st.markdown("**Column names and types:**")
        dtype_df = pd.DataFrame(
            {
                "Column": summary["column_names"],
                "Type": [summary["dtypes"][c] for c in summary["column_names"]],
                "Missing": [summary["missing_values"][c] for c in summary["column_names"]],
            }
        )
        st.dataframe(dtype_df, use_container_width=True, hide_index=True)

        st.markdown("**Column classification:**")
        st.write(f"- **Numeric columns:** {numeric_cols if numeric_cols else 'None'}")
        st.write(f"- **Categorical columns:** {categorical_cols if categorical_cols else 'None'}")

    # --- Visualizations Section ---
    st.subheader("Data Visualizations")

    # Histograms for numeric columns
    if numeric_cols:
        st.markdown("**Numeric column distributions**")
        cols_per_row = 2
        for i in range(0, len(numeric_cols), cols_per_row):
            cols = st.columns(cols_per_row)
            for j, col in enumerate(cols):
                idx = i + j
                if idx < len(numeric_cols):
                    with col:
                        fig = create_histogram(df, numeric_cols[idx])
                        st.plotly_chart(fig, use_container_width=True)

    # Bar charts for categorical columns
    if categorical_cols:
        st.markdown("**Categorical column value counts**")
        cols_per_row = 2
        for i in range(0, len(categorical_cols), cols_per_row):
            cols = st.columns(cols_per_row)
            for j, col in enumerate(cols):
                idx = i + j
                if idx < len(categorical_cols):
                    with col:
                        cat_col = categorical_cols[idx]
                        value_counts = df[cat_col].value_counts()
                        fig = create_bar_chart(value_counts, cat_col)
                        st.plotly_chart(fig, use_container_width=True)

    # Correlation heatmap
    if len(numeric_cols) >= 2:
        st.markdown("**Correlation heatmap**")
        heatmap_fig = create_correlation_heatmap(df, numeric_cols)
        if heatmap_fig:
            st.plotly_chart(heatmap_fig, use_container_width=True)

    # --- AI Insights Section ---
    st.subheader("AI-Generated Insights")

    # API key: check secrets, then env, then prompt user
    api_key = None
    try:
        api_key = st.secrets.get("OPENAI_API_KEY")
    except Exception:
        pass

    if not api_key:
        import os
        api_key = os.environ.get("OPENAI_API_KEY")

    if not api_key:
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="sk-...",
            help="Enter your OpenAI API key. You can also set OPENAI_API_KEY env var or use .streamlit/secrets.toml",
        )

    if st.button("Generate AI Insights"):
        if not api_key:
            st.warning("Please enter your OpenAI API key to generate insights.")
        else:
            with st.spinner("Generating insights..."):
                insights = generate_insights(summary, numeric_stats, categorical_top, api_key)

            if insights and insights[0].startswith("Error:"):
                st.error(insights[0])
            else:
                st.markdown("**Insights:**")
                for insight in insights:
                    st.markdown(f"- {insight}")

else:
    st.info("👆 Upload a CSV file to get started.")
