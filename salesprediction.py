
import pandas as pd
import joblib
import os
import sys

print("\n======================================")
print("       FUTURE SALES PREDICTION")
print("======================================\n")

# --------------------------------
# 1. LOAD TRAINED MODEL
# --------------------------------

try:
    saved = joblib.load("models/sales_model.pkl")

    model = saved["model"]
    features = saved["features"]

    print("Trained model loaded successfully!")

except FileNotFoundError:
    print("ERROR: Trained model not found!")
    print("Please run 05_model_training.py first.")
    sys.exit()

# --------------------------------
# 2. LOAD DAILY SALES HISTORY
# --------------------------------

try:
    data = pd.read_csv("output/daily_sales.csv")

    print("Daily sales dataset loaded successfully!")

except FileNotFoundError:
    print("ERROR: daily_sales.csv not found!")
    sys.exit()

# Check required columns
if "Date" not in data.columns or "Sales" not in data.columns:
    print("ERROR: Date or Sales column is missing!")
    print("Available columns:", data.columns.tolist())
    sys.exit()

# Convert data types
data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
data["Sales"] = pd.to_numeric(data["Sales"], errors="coerce")

data = data.dropna(subset=["Date", "Sales"])

# Sort sales history
data = data.sort_values("Date").reset_index(drop=True)

sales_history = data["Sales"].astype(float).tolist()

last_date = data["Date"].max()

# Check sufficient historical records
if len(sales_history) < 28:
    print("ERROR: At least 28 days of sales history are required.")
    sys.exit()

print("\nLast Historical Date:", last_date.date())

# --------------------------------
# 3. PREDICT NEXT 30 DAYS
# --------------------------------

forecast_results = []

print("\nGenerating future sales predictions...\n")

for i in range(1, 31):

    future_date = last_date + pd.Timedelta(days=i)

    # Create prediction input
    row = {
        "day": future_date.day,
        "month": future_date.month,
        "dayofweek": future_date.dayofweek,
        "dayofyear": future_date.dayofyear,
        "year": future_date.year,

        "lag_1": sales_history[-1],
        "lag_7": sales_history[-7],
        "lag_14": sales_history[-14],
        "lag_28": sales_history[-28],

        "rolling_mean_7": sum(sales_history[-7:]) / 7,
        "rolling_mean_28": sum(sales_history[-28:]) / 28
    }

    input_data = pd.DataFrame([row])[features]

    # Predict sales
    prediction = model.predict(input_data)[0]

    # Sales cannot be negative
    prediction = max(0, float(prediction))

    # Store prediction
    forecast_results.append({
        "Date": future_date.strftime("%Y-%m-%d"),
        "Predicted_Sales": round(prediction, 2)
    })

    # Add predicted value to history
    sales_history.append(prediction)

    print(
        f"{future_date.strftime('%Y-%m-%d')} : "
        f"{prediction:.2f}"
    )

# --------------------------------
# 4. SAVE FORECAST RESULTS
# --------------------------------

os.makedirs("output", exist_ok=True)

forecast = pd.DataFrame(forecast_results)

forecast.to_csv(
    "output/next_30_days_forecast.csv",
    index=False
)

# --------------------------------
# 5. DISPLAY TOTAL PREDICTED SALES
# --------------------------------

total_sales = forecast["Predicted_Sales"].sum()

average_sales = forecast["Predicted_Sales"].mean()

print("\n======================================")
print("       FORECAST SUMMARY")
print("======================================")

print("Forecast Days:", len(forecast))
print("Total Predicted Sales:", round(total_sales, 2))
print("Average Daily Sales:", round(average_sales, 2))

print("\n======================================")
print("      FORECAST COMPLETED!")
print("======================================")

print("\nSaved File:")
print("output/next_30_days_forecast.csv")
