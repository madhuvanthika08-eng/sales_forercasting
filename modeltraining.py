
import pandas as pd
import numpy as np
import joblib
import os
import sys

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("\n======================================")
print("       SALES MODEL TRAINING")
print("======================================\n")

# Create models folder
os.makedirs("models", exist_ok=True)

# Load daily sales dataset
try:
    data = pd.read_csv("output/daily_sales.csv")
    print("Daily sales dataset loaded successfully!")

except FileNotFoundError:
    print("ERROR: daily_sales.csv not found in output folder!")
    sys.exit()

# Check required columns
if "Date" not in data.columns or "Sales" not in data.columns:
    print("ERROR: Required columns are missing!")
    print("Available columns:", data.columns.tolist())
    sys.exit()

# Convert columns
data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
data["Sales"] = pd.to_numeric(data["Sales"], errors="coerce")

# Remove missing values
data = data.dropna(subset=["Date", "Sales"])

# Sort data by date
data = data.sort_values("Date").reset_index(drop=True)

# Check sufficient records
if len(data) < 35:
    print("ERROR: Not enough daily records for model training.")
    print("At least 35 records are required.")
    sys.exit()

print("Total Records:", len(data))

# --------------------------------
# 1. CREATE DATE FEATURES
# --------------------------------

data["day"] = data["Date"].dt.day
data["month"] = data["Date"].dt.month
data["dayofweek"] = data["Date"].dt.dayofweek
data["dayofyear"] = data["Date"].dt.dayofyear
data["year"] = data["Date"].dt.year

# --------------------------------
# 2. CREATE PREVIOUS SALES FEATURES
# --------------------------------

data["lag_1"] = data["Sales"].shift(1)
data["lag_7"] = data["Sales"].shift(7)
data["lag_14"] = data["Sales"].shift(14)
data["lag_28"] = data["Sales"].shift(28)

# Calculate rolling averages using previous sales
data["rolling_mean_7"] = (
    data["Sales"].shift(1).rolling(window=7).mean()
)

data["rolling_mean_28"] = (
    data["Sales"].shift(1).rolling(window=28).mean()
)

# --------------------------------
# 3. SELECT FEATURES
# --------------------------------

features = [
    "day",
    "month",
    "dayofweek",
    "dayofyear",
    "year",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28"
]

# Remove records with missing feature values
data = data.dropna().reset_index(drop=True)

X = data[features]
y = data["Sales"]

# --------------------------------
# 4. SPLIT TRAINING AND TEST DATA
# --------------------------------

split_index = int(len(data) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

if len(X_train) == 0 or len(X_test) == 0:
    print("ERROR: Not enough data for training and testing.")
    sys.exit()

print("\nDATA SPLITTING")
print("--------------------------------------")
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# --------------------------------
# 5. CREATE RANDOM FOREST MODEL
# --------------------------------

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

# Train model
print("\nTraining Machine Learning Model...")

model.fit(X_train, y_train)

print("Model training completed successfully!")

# --------------------------------
# 6. PREDICT SALES
# --------------------------------

predictions = model.predict(X_test)

# --------------------------------
# 7. MODEL EVALUATION
# --------------------------------

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

r2 = r2_score(y_test, predictions)

print("\n======================================")
print("          MODEL EVALUATION")
print("======================================")

print("MAE Score:", round(mae, 2))
print("RMSE Score:", round(rmse, 2))
print("R2 Score:", round(r2, 3))

# --------------------------------
# 8. SAVE TRAINED MODEL
# --------------------------------

joblib.dump(
    {
        "model": model,
        "features": features
    },
    "models/sales_model.pkl"
)

print("\n======================================")
print(" MODEL SAVED SUCCESSFULLY!")
print("======================================")

print("Saved Location: models/sales_model.pkl")
print("\nSTEP 9 COMPLETED SUCCESSFULLY!")
