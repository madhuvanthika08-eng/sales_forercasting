
import pandas as pd
import os

print("=" * 60)
print("                SALES DATA CLEANING")
print("=" * 60)

# Get project folder location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset path
input_file = os.path.join(BASE_DIR, "sales_data.csv")

# Output folder and file
output_folder = os.path.join(BASE_DIR, "..", "output")
output_file = os.path.join(output_folder, "cleaned_sales.csv")

# Check dataset
if not os.path.exists(input_file):
    raise FileNotFoundError(
        "sales_data.csv not found in the dataset folder!"
    )

# Read dataset
data = pd.read_csv(input_file)

# Remove unwanted spaces from column names
data.columns = data.columns.str.strip()

# Check required columns
required_columns = ["Date", "Quantity", "Unit_Price"]

for column in required_columns:
    if column not in data.columns:
        raise ValueError(
            f"Required column missing: {column}\n"
            f"Available columns: {data.columns.tolist()}"
        )

# Create output folder
os.makedirs(output_folder, exist_ok=True)

# BEFORE CLEANING
print("\nBEFORE CLEANING")
print("Total Records:", len(data))

print("\nMissing Values:")
print(data.isnull().sum())

print("\nDuplicate Records:")
print(data.duplicated().sum())

# Remove duplicate rows
data = data.drop_duplicates()

# Convert Date into datetime format
data["Date"] = pd.to_datetime(
    data["Date"],
    errors="coerce"
)

# Convert Quantity into numeric format
data["Quantity"] = pd.to_numeric(
    data["Quantity"],
    errors="coerce"
)

# Convert Unit_Price into numeric format
data["Unit_Price"] = pd.to_numeric(
    data["Unit_Price"],
    errors="coerce"
)

# Calculate Sales
data["Sales"] = (
    data["Quantity"] * data["Unit_Price"]
)

# Remove invalid dates and missing values
data = data.dropna(
    subset=["Date", "Quantity", "Unit_Price", "Sales"]
)

# Remove invalid sales quantities and prices
data = data[
    (data["Quantity"] > 0) &
    (data["Unit_Price"] >= 0)
]

# Sort records by date
data = data.sort_values(by="Date")

# Reset index
data = data.reset_index(drop=True)

# Save cleaned dataset
data.to_csv(output_file, index=False)

# AFTER CLEANING
print("\nAFTER CLEANING")
print("Total Records:", len(data))

print("\nMissing Values:")
print(data.isnull().sum())

print("\nDuplicate Records:")
print(data.duplicated().sum())

# Display cleaned data
print("\nCLEANED DATA PREVIEW")
print(data.head())

# Display total sales
print("\nTOTAL SALES")
print(data["Sales"].sum())

print("\n" + "=" * 60)
print("           DATA CLEANING COMPLETED")
print("=" * 60)

print("\nCleaned dataset saved successfully!")
print("Location:", output_file)
