
import streamlit as st
import pandas as pd
import joblib
import os
import sys

# -----------------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Sales Forecasting Dashboard")
st.write("Sales Analysis and Future Sales Prediction")

st.markdown("---")

# -----------------------------------------
# 2. LOAD DATASETS
# -----------------------------------------

@st.cache_data
def load_data():

    data = pd.read_csv("output/cleaned_sales.csv")
    daily = pd.read_csv("output/daily_sales.csv")
    monthly = pd.read_csv("output/monthly_sales.csv")
    category = pd.read_csv("output/category_sales.csv")
    region = pd.read_csv("output/region_sales.csv")

    forecast = None

    if os.path.exists("output/next_30_days_forecast.csv"):
        forecast = pd.read_csv("output/next_30_days_forecast.csv")

    return data, daily, monthly, category, region, forecast


try:
    data, daily, monthly, category, region, forecast = load_data()

except FileNotFoundError as e:
    st.error(f"Required dataset not found: {e}")
    st.info("Please run Steps 1 to 6 before starting the dashboard.")
    st.stop()


# -----------------------------------------
# 3. LOAD MACHINE LEARNING MODEL
# -----------------------------------------

model = None
features = None

if os.path.exists("models/sales_model.pkl"):

    try:
        saved = joblib.load("models/sales_model.pkl")
        model = saved["model"]
        features = saved["features"]

    except Exception as e:
        st.warning(f"Could not load the trained model: {e}")

else:
    st.warning("Please run 05_model_training.py to train the model.")


# -----------------------------------------
# 4. PREPARE DATA
# -----------------------------------------

date_column = "Date" if "Date" in daily.columns else "Order Date"

daily[date_column] = pd.to_datetime(
    daily[date_column], errors="coerce"
)

daily["Sales"] = pd.to_numeric(
    daily["Sales"], errors="coerce"
)

daily = daily.dropna(subset=[date_column, "Sales"])
daily = daily.sort_values(date_column)

monthly["Sales"] = pd.to_numeric(
    monthly["Sales"], errors="coerce"
)

category["Sales"] = pd.to_numeric(
    category["Sales"], errors="coerce"
)

region["Sales"] = pd.to_numeric(
    region["Sales"], errors="coerce"
)


# -----------------------------------------
# 5. SIDEBAR
# -----------------------------------------

st.sidebar.title("📊 Navigation")

page = st.sidebar.radio(
    "Select Dashboard Section",
    [
        "Overview",
        "Sales Analysis",
        "Visualizations",
        "Future Prediction"
    ]
)


# -----------------------------------------
# 6. OVERVIEW
# -----------------------------------------

if page == "Overview":

    st.header("🏢 Business Overview")

    total_revenue = data["Sales"].sum()

    total_orders = len(data)

    total_quantity = (
        data["Quantity"].sum()
        if "Quantity" in data.columns else 0
    )

    total_profit = (
        data["Profit"].sum()
        if "Profit" in data.columns else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "💰 Total Revenue",
        f"₹{total_revenue:,.2f}"
    )

    col2.metric(
        "📦 Total Orders",
        f"{total_orders:,}"
    )

    col3.metric(
        "🛒 Total Quantity",
        f"{total_quantity:,.0f}"
    )

    col4.metric(
        "📈 Total Profit",
        f"₹{total_profit:,.2f}"
    )

    st.divider()

    st.subheader("📋 Sales Dataset")

    st.dataframe(
        data.head(20),
        use_container_width=True
    )

    st.subheader("📅 Daily Sales Summary")

    st.line_chart(
        daily.set_index(date_column)["Sales"]
    )


# -----------------------------------------
# 7. SALES ANALYSIS
# -----------------------------------------

elif page == "Sales Analysis":

    st.header("📊 Detailed Sales Analysis")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Monthly Sales")

        st.line_chart(
            monthly.set_index("Month")["Sales"]
        )

    with col2:

        st.subheader("Category-wise Sales")

        st.bar_chart(
            category.set_index("Category")["Sales"]
        )

    st.divider()

    st.subheader("🌍 Region-wise Sales")

    st.bar_chart(
        region.set_index("Region")["Sales"]
    )

    st.subheader("📋 Category Sales Data")

    st.dataframe(category, use_container_width=True)

    st.subheader("📋 Region Sales Data")

    st.dataframe(region, use_container_width=True)


# -----------------------------------------
# 8. SALES VISUALIZATIONS
# -----------------------------------------

elif page == "Visualizations":

    st.header("📈 Sales Visualizations")

    graph_files = [
        ("Daily Sales Graph", "graphs/daily_sales.png"),
        ("Monthly Sales Graph", "graphs/monthly_sales.png"),
        ("Category-wise Sales", "graphs/category_sales.png"),
        ("Region-wise Sales", "graphs/region_sales.png"),
        ("Sales Trend Graph", "graphs/sales_trend.png")
    ]

    for title, path in graph_files:

        st.subheader(title)

        if os.path.exists(path):

            st.image(
                path,
                use_container_width=True
            )

        else:

            st.warning(
                f"Graph not found: {path}. "
                "Please run your visualization program."
            )


# -----------------------------------------
# 9. FUTURE SALES PREDICTION
# -----------------------------------------

elif page == "Future Prediction":

    st.header("🔮 Next 30 Days Sales Forecast")

    if forecast is not None:

        forecast["Date"] = pd.to_datetime(
            forecast["Date"], errors="coerce"
        )

        forecast["Predicted_Sales"] = pd.to_numeric(
            forecast["Predicted_Sales"], errors="coerce"
        )

        forecast = forecast.dropna(
            subset=["Date", "Predicted_Sales"]
        )

        total_prediction = forecast["Predicted_Sales"].sum()

        average_prediction = forecast["Predicted_Sales"].mean()

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Predicted Sales",
            f"₹{total_prediction:,.2f}"
        )

        col2.metric(
            "Average Daily Sales",
            f"₹{average_prediction:,.2f}"
        )

        st.subheader("📈 Future Sales Trend")

        st.line_chart(
            forecast.set_index("Date")["Predicted_Sales"]
        )

        st.subheader("📋 Forecast Details")

        st.dataframe(
            forecast,
            use_container_width=True
        )

        st.download_button(
            label="⬇️ Download Forecast CSV",
            data=forecast.to_csv(index=False),
            file_name="sales_forecast.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No forecast file found. "
            "Run 06_test_prediction.py first."
        )

    st.divider()

    st.subheader("Generate New 30-Day Forecast")

    if st.button("🚀 Generate Forecast"):

        if model is None:

            st.error("Please train the Machine Learning model first.")

        elif len(daily) < 28:

            st.error("At least 28 historical daily records are required.")

        else:

            history = daily["Sales"].astype(float).tolist()

            last_date = daily[date_column].max()

            results = []

            for i in range(1, 31):

                future_date = last_date + pd.Timedelta(days=i)

                row = {
                    "day": future_date.day,
                    "month": future_date.month,
                    "dayofweek": future_date.dayofweek,
                    "dayofyear": future_date.dayofyear,
                    "year": future_date.year,

                    "lag_1": history[-1],
                    "lag_7": history[-7],
                    "lag_14": history[-14],
                    "lag_28": history[-28],

                    "rolling_mean_7": sum(history[-7:]) / 7,
                    "rolling_mean_28": sum(history[-28:]) / 28
                }

                input_data = pd.DataFrame([row])[features]

                prediction = model.predict(input_data)[0]

                prediction = max(0, float(prediction))

                results.append({
                    "Date": future_date,
                    "Predicted_Sales": round(prediction, 2)
                })

                history.append(prediction)

            result_df = pd.DataFrame(results)

            os.makedirs("output", exist_ok=True)

            result_df.to_csv(
                "output/next_30_days_forecast.csv",
                index=False
            )

            st.success("30-day forecast generated successfully!")

            st.metric(
                "Total Predicted Sales",
                f"₹{result_df['Predicted_Sales'].sum():,.2f}"
            )

            st.line_chart(
                result_df.set_index("Date")["Predicted_Sales"]
            )

            st.dataframe(
                result_df,
                use_container_width=True
            )

            st.download_button(
                "⬇️ Download New Forecast",
                data=result_df.to_csv(index=False),
                file_name="new_sales_forecast.csv",
                mime="text/csv"
            )


# -----------------------------------------
# 10. FOOTER
# -----------------------------------------

st.divider()

st.caption(
    "Sales Forecasting Project | Python | Pandas | "
    "NumPy | Scikit-learn | Random Forest | Streamlit"
)

st.caption(
    "Forecasts are estimates based on historical sales data "
    "and are not guaranteed future results."
)
