"""
AI insight generation module for the AI Data Analyst Assistant.
Uses OpenAI API to generate meaningful insights from dataset summaries.
"""

from openai import OpenAI
from typing import List


def generate_insights(
    summary_data: dict,
    numeric_stats: dict,
    categorical_top_values: dict,
    api_key: str,
) -> List[str]:
    """
    Send dataset information to an LLM and generate 3-5 meaningful insights.

    Args:
        summary_data: Dataset summary (rows, columns, dtypes, missing values)
        numeric_stats: Descriptive statistics for numeric columns
        categorical_top_values: Top value counts per categorical column
        api_key: OpenAI API key

    Returns:
        List of insight strings, or list with error message on failure
    """
    if not api_key or not api_key.strip():
        return ["Error: Please provide an OpenAI API key to generate insights."]

    # Build the context for the LLM
    context_parts = []

    # Dataset summary
    context_parts.append("## Dataset Summary")
    context_parts.append(f"- Rows: {summary_data.get('rows', 'N/A')}")
    context_parts.append(f"- Columns: {summary_data.get('columns', 'N/A')}")
    context_parts.append(f"- Column names: {summary_data.get('column_names', [])}")
    context_parts.append(f"- Data types: {summary_data.get('dtypes', {})}")
    context_parts.append(f"- Missing values per column: {summary_data.get('missing_values', {})}")

    # Numeric statistics
    if numeric_stats:
        context_parts.append("\n## Numeric Column Statistics")
        for col, stats in numeric_stats.items():
            context_parts.append(f"\n{col}:")
            for key, val in stats.items():
                if val is not None:
                    context_parts.append(f"  - {key}: {val}")

    # Categorical top values
    if categorical_top_values:
        context_parts.append("\n## Top Values in Categorical Columns")
        for col, values in categorical_top_values.items():
            context_parts.append(f"\n{col}: {values}")

    context = "\n".join(context_parts)

    prompt = f"""You are an experienced data analyst. Given the following dataset summary and statistics, generate 3-5 meaningful insights about the data.

Focus on:
- Trends and patterns
- Potential anomalies or outliers
- High-value or dominant categories
- Correlations between variables (if numeric stats suggest it)
- Unusual patterns or data quality issues

Return each insight as a separate bullet point. Be concise but insightful. Do not include headers or numbering, just the bullet points.

Dataset Information:
{context}

Insights:"""

    try:
        client = OpenAI(api_key=api_key.strip())
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are a data analyst. Return only bullet-point insights, one per line, starting with - or *.",
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=500,
        )

        content = response.choices[0].message.content.strip()

        # Parse response into list of insights (bullet points)
        insights = []
        for line in content.split("\n"):
            line = line.strip()
            if not line:
                continue
            # Remove leading bullet characters (-, *, •)
            if line.startswith("- ") or line.startswith("* ") or line.startswith("• "):
                line = line[2:].strip()
            elif line.startswith("-") or line.startswith("*") or line.startswith("•"):
                line = line[1:].strip()
            if line:
                insights.append(line)

        return insights if insights else [content]

    except Exception as e:
        error_msg = str(e)
        if "api_key" in error_msg.lower() or "authentication" in error_msg.lower():
            return ["Error: Invalid OpenAI API key. Please check your key and try again."]
        if "rate" in error_msg.lower() or "quota" in error_msg.lower():
            return ["Error: API rate limit exceeded. Please try again later."]
        return [f"Error: Failed to generate insights. {error_msg}"]
