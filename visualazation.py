
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

print("\n======================================")
print("       SALES DATA VISUALIZATION")
print("======================================\n")

# Create graphs folder
os.makedirs("graphs", exist_ok=True)

sns.set_theme(style="whitegrid")

# Load datasets
try:
    daily = pd.read_csv("output/daily_sales.csv")
    monthly = pd.read_csv("output/monthly_sales.csv")
    category = pd.read_csv("output/category_sales.csv")
    region = pd.read_csv("output/region_sales.csv")

    print("Datasets loaded successfully!")

except FileNotFoundError as e:
    print("CSV file not found:", e)
    sys.exit()

# Check required columns
required = {
    "daily": ["Date", "Sales"],
    "monthly": ["Month", "Sales"],
    "category": ["Category", "Sales"],
    "region": ["Region", "Sales"]
}

datasets = {
    "daily": daily,
    "monthly": monthly,
    "category": category,
    "region": region
}

for name, columns in required.items():
    for column in columns:
        if column not in datasets[name].columns:
            print(f"Missing column: {column} in {name} dataset")
            print("Available columns:", datasets[name].columns.tolist())
            sys.exit()

# Convert data types
daily["Date"] = pd.to_datetime(daily["Date"], errors="coerce")

for df in datasets.values():
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")

# Remove missing values
daily.dropna(subset=["Date", "Sales"], inplace=True)
monthly.dropna(subset=["Month", "Sales"], inplace=True)
category.dropna(subset=["Category", "Sales"], inplace=True)
region.dropna(subset=["Region", "Sales"], inplace=True)

daily = daily.sort_values("Date")

print("\nCreating sales graphs...\n")

# 1. Daily Sales Graph
plt.figure(figsize=(12, 5))
plt.plot(daily["Date"], daily["Sales"], marker="o")
plt.title("Daily Sales Analysis")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graphs/daily_sales.png", dpi=300)
plt.close()

print("1. Daily sales graph created!")

# 2. Monthly Sales Graph
plt.figure(figsize=(12, 5))
plt.plot(monthly["Month"].astype(str), monthly["Sales"], marker="o")
plt.title("Monthly Sales Analysis")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graphs/monthly_sales.png", dpi=300)
plt.close()

print("2. Monthly sales graph created!")

# 3. Category-wise Sales Graph
plt.figure(figsize=(9, 5))
sns.barplot(x="Category", y="Sales", data=category)
plt.title("Category-wise Sales Analysis")
plt.xlabel("Category")
plt.ylabel("Sales")
plt.tight_layout()
plt.savefig("graphs/category_sales.png", dpi=300)
plt.close()

print("3. Category-wise sales graph created!")

# 4. Region-wise Sales Graph
plt.figure(figsize=(9, 5))
sns.barplot(x="Region", y="Sales", data=region)
plt.title("Region-wise Sales Analysis")
plt.xlabel("Region")
plt.ylabel("Sales")
plt.tight_layout()
plt.savefig("graphs/region_sales.png", dpi=300)
plt.close()

print("4. Region-wise sales graph created!")

# 5. Sales Trend Graph
daily["Sales Trend"] = daily["Sales"].rolling(
    window=30, min_periods=1
).mean()

plt.figure(figsize=(12, 5))
plt.plot(daily["Date"], daily["Sales Trend"], linewidth=2)
plt.title("30-Day Sales Trend")
plt.xlabel("Date")
plt.ylabel("Average Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graphs/sales_trend.png", dpi=300)
plt.close()

print("5. Sales trend graph created!")

print("\n======================================")
print(" ALL GRAPHS CREATED SUCCESSFULLY!")
print("======================================")
print("Check the graphs folder.")
