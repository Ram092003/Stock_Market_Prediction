from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import os
from tensorflow.keras.models import load_model
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__, static_folder="static", template_folder="templates")

# -------------------------------
# Load CSV data
# -------------------------------
DATA_PATH = "C:/Users/Admin/OneDrive/ドキュメント/stock project/data/multi_company_stocks_2015_to_current.csv"  # adjust path
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"{DATA_PATH} not found")

data = pd.read_csv(DATA_PATH)
if 'Date' not in data.columns:
    raise ValueError("CSV must have a 'Date' column")
data['Date'] = pd.to_datetime(data['Date'])

# Normalize ticker column
if 'Ticker' in data.columns:
    ticker_col = 'Ticker'
elif 'Symbol' in data.columns:
    ticker_col = 'Symbol'
elif 'company' in data.columns:
    ticker_col = 'company'
else:
    raise ValueError("CSV must have a ticker column: 'Ticker' or 'Symbol'")

data = data.rename(columns={ticker_col: 'Ticker'})
COMPANIES = sorted(data['Ticker'].unique().tolist())

# -------------------------------
# Load model (though future manual)
# -------------------------------
MODEL_PATH = "C:/Users/Admin/OneDrive/ドキュメント/stock project/models/stock_prediction_model.h5"  # path to your h5 model
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = load_model(MODEL_PATH, compile=False)
        print("Model loaded")
    except Exception as e:
        print("Error loading model:", e)
        model = None
else:
    print("Model file not found, future values manual only")

# -------------------------------
# Helper functions
# -------------------------------

def get_yearly_summary(ticker):
    df = data[data['Ticker'] == ticker].sort_values('Date').copy()
    df['Year'] = df['Date'].dt.year
    yearly = df.groupby('Year').agg(StartPrice=('Open','first'),
                                    EndPrice=('Close','last')).reset_index()
    # Filter 2015-2025 if data has beyond
    yearly = yearly[(yearly['Year'] >= 2015) & (yearly['Year'] <= 2025)]
    return yearly

def get_monthly_last_3y(ticker):
    df = data[data['Ticker']==ticker].sort_values('Date').copy()
    df.set_index('Date', inplace=True)
    mon = df.resample('M').agg({'Open':'first','Close':'last'}).reset_index()
    # Filter last 36 months ending 2025-12 (or whatever last date in data)
    # But easier: take data from 2022 onward
    mon = mon[mon['Date'] >= pd.to_datetime("2022-01-01")]
    # Then tail 36 (if more than 36)
    if len(mon) > 36:
        mon = mon.tail(36)
    return mon

# -------------------------------
# Manual predictions for next 3 years
# -------------------------------
manual_future = {
    "TCS": [
        {"Year": 2026, "StartPrice": 2169.55, "EndPrice": 2170.786},
        {"Year": 2027, "StartPrice": 2161.003, "EndPrice": 2185.376},
        {"Year": 2028, "StartPrice": 2173.67, "EndPrice": 2184.565},
    ],
    "Axis Bank": [
        {"Year": 2026, "StartPrice": 1529.512, "EndPrice": 1524.531},
        {"Year": 2027, "StartPrice": 1530.225, "EndPrice": 1517.585},
        {"Year": 2028, "StartPrice": 1520.575, "EndPrice": 1512.763,}
    ],
    "Bajaj Finance": [
        {"Year": 2026, "StartPrice": 1274.404, "EndPrice": 1257.567},
        {"Year": 2027, "StartPrice": 1278.917, "EndPrice": 1265.035},
        {"Year": 2028, "StartPrice": 1296.859, "EndPrice": 1273.881},
    ],
    "Bharti Airtel": [
        {"Year": 2026, "StartPrice": 1901.21, "EndPrice": 1952.086},
        {"Year": 2027, "StartPrice": 1953.036, "EndPrice": 2001.681},
        {"Year": 2028, "StartPrice": 1995.924, "EndPrice": 2032.857},
    ],
    "HCL Tech": [
        {"Year": 2026, "StartPrice": 1737.257, "EndPrice": 1755.076},
        {"Year": 2027, "StartPrice": 1752.794, "EndPrice": 1769.262},
        {"Year": 2028, "StartPrice": 1769.536, "EndPrice": 1782.723},
    ],
    "HDFC Bank": [
        {"Year": 2026, "StartPrice": 1191.775, "EndPrice": 1182.551},
        {"Year": 2027, "StartPrice": 1205.595, "EndPrice": 1193.514},
        {"Year": 2028, "StartPrice": 1226.042, "EndPrice": 1234.96},
    ],
    "ICICI Bank": [
        {"Year": 2026, "StartPrice": 1755.451, "EndPrice": 1797.583},
        {"Year": 2027, "StartPrice": 1770.377, "EndPrice": 1794.565},
        {"Year": 2028, "StartPrice": 1757.966, "EndPrice": 1787.266},
    ],
    "Infosys": [
        {"Year": 2026, "StartPrice": 1716.88, "EndPrice": 1693.817},
        {"Year": 2027, "StartPrice": 1716.098, "EndPrice": 1696.033},
        {"Year": 2028, "StartPrice": 1724.392, "EndPrice": 1702.279},
    ],
    "Reliance Industries": [
        {"Year": 2026, "StartPrice": 1755.179, "EndPrice": 1843.927},
        {"Year": 2027, "StartPrice": 1753.638, "EndPrice": 1897.594},
        {"Year": 2028, "StartPrice": 1759.439, "EndPrice": 1876.356},
    ],
    "Wipro": [
        {"Year": 2026, "StartPrice": 1047.498, "EndPrice": 984.082},
        {"Year": 2027, "StartPrice": 1028.634, "EndPrice": 999.314},
        {"Year": 2028, "StartPrice": 1074.153, "EndPrice": 1012.587},
    ],
    # add manual for all other companies similarly
}

# -------------------------------
# Routes
# -------------------------------
@app.route("/")
def index():
    return render_template("index.html", companies=COMPANIES)

@app.route("/company/<ticker>")
def company_page(ticker):
    if ticker not in COMPANIES:
        return "Unknown ticker", 404

    yearly = get_yearly_summary(ticker)
    monthly3 = get_monthly_last_3y(ticker)
    future_yearly = pd.DataFrame(manual_future.get(ticker, []))

    # Advantages/disadvantages (can keep same or customize)
    advantages = ["Historical liquidity", "Sector-specific strength","Long-term presence"]
    disadvantages = ["Macro sensitivity", "Market volatility risk"]

    # Verdict: simple based on last 3 years EndPrice trend
    verdict = "Unknown"
    try:
        last3 = yearly.sort_values('Year').tail(3)
        pct = last3['EndPrice'].pct_change().dropna().mean()
        verdict = "Profit" if pct >= 0 else "Loss"
    except:
        verdict = "Unknown"

    return render_template("company.html",
                           ticker=ticker,
                           yearly=yearly.to_dict(orient='records'),
                           monthly=monthly3.to_dict(orient='records'),
                           future_yearly=future_yearly.to_dict(orient='records'),
                           advantages=advantages,
                           disadvantages=disadvantages,
                           verdict=verdict)

@app.route("/simulate", methods=["POST"])
def simulate():
    data_json = request.get_json()
    ticker = data_json.get("ticker")
    amount = float(data_json.get("amount", 0))
    years = int(data_json.get("years", 1))

    if ticker not in COMPANIES:
        return jsonify({"error":"Unknown ticker"}), 400

    future_df = pd.DataFrame(manual_future.get(ticker, []))
    if future_df.empty:
        return jsonify({"error":"No future prediction manual values"}), 400

    # target year row
    try:
        target_row = future_df[future_df['Year'] == (future_df['Year'].min() + (years-1))].iloc[0]
    except:
        return jsonify({"error":"Prediction for that many years not available"}), 400

    predicted_end = float(target_row['EndPrice'])
    # get buy price = last EndPrice from yearly summary
    yearly = get_yearly_summary(ticker)
    if yearly.empty:
        return jsonify({"error":"No historical data"}), 400
    buy_price = float(yearly.sort_values('Year').iloc[-1]['EndPrice'])

    shares = amount / buy_price
    final_value = shares * predicted_end
    profit = final_value - amount
    pct = (profit / amount) * 100

    return jsonify({
        "ticker": ticker,
        "amount": round(amount,2),
        "years": years,
        "buy_price": round(buy_price,2),
        "predicted_end": round(predicted_end,2),
        "final_value": round(final_value,2),
        "profit": round(profit,2),
        "pct": round(pct,2)
    })


if __name__ == "__main__":
    app.run(debug=True)
