# AI Data Analyst Assistant

A Streamlit-based MVP that allows you to upload CSV datasets, view automatic summaries and visualizations, and get AI-generated insights using the OpenAI API.

## Features

- **CSV Upload**: Upload `.csv` files via a simple web interface
- **Dataset Summary**: Automatic computation of rows, columns, data types, missing values, and column classification (numeric vs categorical)
- **Automatic Visualizations**:
  - Histograms for each numeric column
  - Bar charts for each categorical column (value counts)
  - Correlation heatmap for numeric columns
- **AI Insights**: Generate 3–5 meaningful insights (trends, anomalies, correlations, patterns) using OpenAI's GPT model

## Prerequisites

- Python 3.8 or higher
- OpenAI API key (for AI insights feature)

## Installation

1. Navigate to the project directory:

   ```bash
   cd ai-data-analyst-assistant
   ```

2. (Optional) Create a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Running the App

```bash
streamlit run app.py
```

The app will open in your default browser (typically at http://localhost:8501).

## OpenAI API Key

To use the AI insights feature, you need an OpenAI API key. You can provide it in one of three ways:

1. **In the app**: Enter your API key in the text input when prompted (it will be masked).
2. **Environment variable**: Set `OPENAI_API_KEY` before running:
   ```bash
   export OPENAI_API_KEY="sk-your-key-here"
   streamlit run app.py
   ```
3. **Streamlit secrets** (for local development): Create `.streamlit/secrets.toml` in the project directory:
   ```toml
   OPENAI_API_KEY = "sk-your-key-here"
   ```

## Project Structure

```
ai-data-analyst-assistant/
├── app.py              # Streamlit UI
├── analysis.py         # Dataset summary functions
├── charts.py           # Visualization functions
├── ai_insights.py      # AI insight generation
├── requirements.txt    # Dependencies
└── README.md           # This file
```

## User Flow

1. Open the Streamlit app
2. Upload a CSV file
3. View the dataset summary (rows, columns, types, missing values)
4. Explore automatic visualizations (histograms, bar charts, correlation heatmap)
5. Enter your OpenAI API key (if not set) and click "Generate AI Insights" to get AI-generated analysis
