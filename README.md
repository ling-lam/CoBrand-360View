# 🏦 CoBrand360 — AI-Powered Card Portfolio Intelligence

CoBrand360 analyzes cobrand credit card customer data using large language models (Gemini with Ollama fallback) to segment customers, assess risk, and generate actionable insights. It outputs a formatted Excel report and an interactive HTML dashboard — all in one run.

---

## ✨ Features

- **AI Segmentation** — classifies each customer into one of six behavioral segments using Gemini (`gemini-3-flash-preview`) with automatic fallback to a local Ollama (`llama3`) model
- **Risk Scoring** — assigns Low / Medium / High risk levels per customer
- **Parallel Batch Processing** — sends customers to the AI in batches of 50 with up to 3 concurrent threads to stay within token limits and maximize speed
- **Smart Caching** — saves results to `segmentation_cache.csv` after each batch so interrupted runs can resume without re-calling the AI
- **Executive Summary** — AI-generated C-suite narrative summarizing the full portfolio
- **Excel Report** (`Card_Portfolio_Insights.xlsx`) — three styled sheets: Executive Summary, Customer Detail, and Risk & Segment Summary
- **Interactive HTML Dashboard** (`Card_Portfolio_Insights.html`) — clickable tiles, segment bars, risk pills, and a searchable customer modal

---

## 📁 Project Structure

```
cobrand360/
├── cobrand_360.py               # Main pipeline script
├── mock_customers.xlsx          # Sample customer data (for testing)
├── segmentation_cache.csv       # Auto-generated cache (gitignored)
├── Card_Portfolio_Insights.xlsx # Auto-generated Excel report (gitignored)
├── Card_Portfolio_Insights.html # Auto-generated HTML dashboard (gitignored)
├── .env                         # API keys — never commit this
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/cobrand360.git
cd cobrand360
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
# macOS / Linux
source venv/bin/activate
# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your API keys

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

> **Note:** The script uses [LiteLLM](https://github.com/BerriAI/litellm) to call Gemini. If Gemini fails or is unavailable, it automatically falls back to a locally running [Ollama](https://ollama.com/) instance with `llama3:latest`.

### 5. (Optional) Set up Ollama for local fallback

```bash
# Install Ollama from https://ollama.com, then pull the model:
ollama pull llama3
```

### 6. Run the pipeline

```bash
python cobrand_360.py
```

A file picker dialog will open. Select your customer Excel file (`.xlsx`). The script will:

1. Load and validate customer data
2. Segment all customers via AI (batched + parallel + cached)
3. Generate an executive summary
4. Save `Card_Portfolio_Insights.xlsx` and `Card_Portfolio_Insights.html` to the project folder

---

## 📊 Input Data Format

Your Excel file must contain a sheet with these columns:

| Column | Description |
|---|---|
| `Customer_ID` | Unique identifier |
| `Name` | Customer name |
| `Partner_Brand` | Cobrand partner (e.g., Amazon, Hilton) |
| `Months_Active` | Account tenure in months |
| `Monthly_Spend_USD` | Average monthly spend |
| `Primary_Spend_Category` | Top spending category |
| `Rewards_Balance_Points` | Current unredeemed points |
| `Rewards_Redeemed_Points` | Points redeemed to date |
| `Last_Transaction_Days_Ago` | Days since last purchase |
| `Missed_Payments_Last_12Mo` | Missed payments in past year |
| `Credit_Limit_USD` | Total credit limit |
| `Credit_Utilization_Pct` | Current utilization percentage |

See `mock_customers.xlsx` for a working example.

---

## 🧠 Customer Segments

| Segment | Description |
|---|---|
| **High Value** | Heavy spenders with strong engagement |
| **Loyal Redeemer** | Actively earns and redeems rewards |
| **At Risk of Attrition** | Disengaging — needs retention action |
| **Low Engagement** | Rarely transacts; underutilizing card |
| **Needs Activation** | New or dormant accounts |
| **Rewards Optimizer** | Strategically maximizes points/cashback |

---

## ⚙️ Configuration

Adjust these constants at the top of `cobrand_360.py`:

```python
BATCH_SIZE      = 50   # Customers per AI call
MAX_RETRIES     = 3    # Retry attempts per batch
REQUEST_TIMEOUT = 60   # Seconds before an AI call is considered hung
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.