
import pandas as pd
import os

print("=" * 60)
print("             SALES DATA UNDERSTANDING")
print("=" * 60)

# Get current folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset path
file_path = os.path.join(BASE_DIR, "sales_data.csv")

# Check file
if not os.path.exists(file_path):
    raise FileNotFoundError("sales_data.csv not found!")

# Read dataset
data = pd.read_csv(file_path)

# Remove extra spaces
data.columns = data.columns.str.strip()

# Create Sales column if it does not exist
if "Sales" not in data.columns:
    if "Quantity" in data.columns and "Unit_Price" in data.columns:
        data["Sales"] = (
            pd.to_numeric(data["Quantity"], errors="coerce") *
            pd.to_numeric(data["Unit_Price"], errors="coerce")
        )
    else:
        raise ValueError("Quantity or Unit_Price column is missing!")

# Check Date column
if "Date" not in data.columns:
    raise ValueError("Date column is missing!")

# 1. First five records
print("\n1. FIRST FIVE RECORDS")
print(data.head())

# 2. Last five records
print("\n2. LAST FIVE RECORDS")
print(data.tail())

# 3. Dataset shape
print("\n3. DATASET SHAPE")
print("Rows:", data.shape[0])
print("Columns:", data.shape[1])

# 4. Column names
print("\n4. COLUMN NAMES")
print(data.columns.tolist())

# 5. Data types
print("\n5. DATA TYPES")
print(data.dtypes)

# 6. Dataset information
print("\n6. DATASET INFORMATION")
data.info()

# 7. Missing values
print("\n7. MISSING VALUES")
print(data.isnull().sum())

# 8. Duplicate records
print("\n8. DUPLICATE RECORDS")
print("Total Duplicates:", data.duplicated().sum())

# 9. Sales statistics
print("\n9. SALES STATISTICS")
print(data["Sales"].describe())

# 10. Date range
print("\n10. DATE RANGE")
dates = pd.to_datetime(data["Date"], errors="coerce")

print("Start Date:", dates.min())
print("End Date:", dates.max())

# 11. Total sales
print("\n11. TOTAL SALES")
print("Total Sales:", data["Sales"].sum())

# 12. Category-wise sales
print("\n12. CATEGORY-WISE SALES")
print(data.groupby("Category")["Sales"].sum())

# 13. Region-wise sales
print("\n13. REGION-WISE SALES")
print(data.groupby("Region")["Sales"].sum())

print("\n" + "=" * 60)
print("       DATA UNDERSTANDING COMPLETED")
print("=" * 60)
