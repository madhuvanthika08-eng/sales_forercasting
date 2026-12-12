
import pandas as pd
import os

print("=" * 60)
print("       SALES EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Get project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# File paths
input_file = os.path.join(
    BASE_DIR, "..", "output", "cleaned_sales.csv"
)

output_folder = os.path.join(
    BASE_DIR, "..", "output"
)

# Check cleaned dataset
if not os.path.exists(input_file):
    raise FileNotFoundError(
        "Cleaned dataset not found!\n"
        "Run 02_cleaning.py first."
    )

# Read cleaned dataset
data = pd.read_csv(input_file)

# Remove extra spaces from column names
data.columns = data.columns.str.strip()

# Check required columns
required_columns = [
    "Date", "Order_ID", "Product",
    "Category", "Quantity", "Unit_Price",
    "Region", "Sales"
]

for column in required_columns:
    if column not in data.columns:
        raise ValueError(
            f"Missing column: {column}\n"
            f"Available columns: {data.columns.tolist()}"
        )

# Convert date column
data["Date"] = pd.to_datetime(
    data["Date"], errors="coerce"
)

# Create output folder
os.makedirs(output_folder, exist_ok=True)

# Convert numeric columns
data["Sales"] = pd.to_numeric(
    data["Sales"], errors="coerce"
)

data["Quantity"] = pd.to_numeric(
    data["Quantity"], errors="coerce"
)

# Remove invalid records
data = data.dropna(
    subset=["Date", "Sales", "Quantity"]
)

# ------------------------------------------------
# 1. BUSINESS SUMMARY
# ------------------------------------------------

print("\n1. BUSINESS SUMMARY")

total_revenue = data["Sales"].sum()
total_orders = data["Order_ID"].nunique()
total_quantity = data["Quantity"].sum()

print("Total Revenue:", round(total_revenue, 2))
print("Total Orders:", total_orders)
print("Total Quantity Sold:", total_quantity)

# Your dataset does not contain Profit.
print("Total Profit: Not available in this dataset")

# ------------------------------------------------
# 2. CATEGORY-WISE SALES
# ------------------------------------------------

print("\n2. CATEGORY-WISE SALES")

category_sales = (
    data.groupby("Category")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

print(category_sales)

# ------------------------------------------------
# 3. REGION-WISE SALES
# ------------------------------------------------

print("\n3. REGION-WISE SALES")

region_sales = (
    data.groupby("Region")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

print(region_sales)

# ------------------------------------------------
# 4. PRODUCT-WISE SALES
# ------------------------------------------------

print("\n4. TOP 10 PRODUCTS")

product_sales = (
    data.groupby("Product")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

print(product_sales.head(10))

# ------------------------------------------------
# 5. DAILY SALES
# ------------------------------------------------

print("\n5. DAILY SALES")

daily_sales = (
    data.groupby(data["Date"].dt.normalize())["Sales"]
    .sum()
    .reset_index()
)

daily_sales.columns = ["Date", "Sales"]

# Fill missing calendar dates with zero sales
all_dates = pd.date_range(
    start=daily_sales["Date"].min(),
    end=daily_sales["Date"].max(),
    freq="D"
)

daily_sales = (
    daily_sales.set_index("Date")
    .reindex(all_dates, fill_value=0)
    .rename_axis("Date")
    .reset_index()
)

# ------------------------------------------------
# 6. MONTHLY SALES
# ------------------------------------------------

print("\n6. MONTHLY SALES")

daily_sales["Month"] = (
    daily_sales["Date"].dt.to_period("M").astype(str)
)

monthly_sales = (
    daily_sales.groupby("Month")["Sales"]
    .sum()
    .reset_index()
)

print(monthly_sales)

# ------------------------------------------------
# 7. CUSTOMER TYPE SALES
# ------------------------------------------------

print("\n7. CUSTOMER TYPE SALES")

if "Customer_Type" in data.columns:
    customer_sales = (
        data.groupby("Customer_Type")["Sales"]
        .sum()
        .sort_values(ascending=False)
    )

    print(customer_sales)

    customer_sales.to_csv(
        os.path.join(output_folder, "customer_sales.csv")
    )

# ------------------------------------------------
# 8. SAVE ANALYSIS FILES
# ------------------------------------------------

category_sales.to_csv(
    os.path.join(output_folder, "category_sales.csv")
)

region_sales.to_csv(
    os.path.join(output_folder, "region_sales.csv")
)

product_sales.to_csv(
    os.path.join(output_folder, "product_sales.csv")
)

daily_sales.to_csv(
    os.path.join(output_folder, "daily_sales.csv"),
    index=False
)

monthly_sales.to_csv(
    os.path.join(output_folder, "monthly_sales.csv"),
    index=False
)

# ------------------------------------------------
# 9. DISPLAY DAILY SALES
# ------------------------------------------------

print("\n8. DAILY SALES PREVIEW")
print(daily_sales.head(10))

# ------------------------------------------------
# 10. FINAL MESSAGE
# ------------------------------------------------

print("\n" + "=" * 60)
print("       EDA COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nAnalysis files saved in:", output_folder)
