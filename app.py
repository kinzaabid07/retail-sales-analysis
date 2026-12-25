import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os
from core.pipeline import RetailPipeline
from core.model import DemandModel
st.set_page_config(
    page_title="Retail Sales Analysis",
    layout="wide"
)
st.title("Retail Sales & Product Demand Analysis System")
st.write(
    "Upload a retail CSV dataset to analyze sales and product demand."
)
uploaded_file = st.file_uploader(
    "Upload CSV Dataset",
    type=["csv"]
)
if uploaded_file is not None:
    source = uploaded_file
else:
    default_file = "data/cleaned_retail_data.csv"
    if os.path.exists(default_file):
        source = default_file
        st.info("Using the default cleaned dataset.")
    else:
        source = None
        st.warning("Please upload a CSV file.")
if source is not None:
    try:
        pipeline = RetailPipeline()
        results = pipeline.run(source)
        data = results["cleaned_data"]
        st.subheader("Dataset Preview")
        st.dataframe(data.head())
        st.subheader("Sales Summary")
        summary = results["summary"]
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Records", summary["Total Records"])
        col2.metric("Total Sales", summary["Total Sales"])
        col3.metric("Total Products", summary["Total Products"])
        st.write("Total Countries:", summary["Total Countries"])
        st.write("Average Sales:", summary["Average Sales"])
        # Country filter
        st.subheader("Country Filter")
        countries = sorted(data["Country"].dropna().unique())
        selected_country = st.selectbox(
            "Select Country",
            ["All Countries"] + countries
        )
        if selected_country == "All Countries":
            chart_data = data
        else:
            chart_data = data[
                data["Country"] == selected_country
            ]
        # Graph 1: Monthly sales
        st.subheader("1. Monthly Sales")
        monthly = (
            chart_data.groupby(
                chart_data["InvoiceDate"].dt.to_period("M")
            )["Sales"].sum()
        )
        fig, ax = plt.subplots()
        ax.plot(monthly.index.astype(str), monthly.values, marker="o")
        ax.set_xlabel("Month")
        ax.set_ylabel("Sales")
        ax.tick_params(axis="x", rotation=45)
        st.pyplot(fig)
        plt.close(fig)
        # Graph 2: Top products
        st.subheader("2. Top 10 Products")
        top = (
            chart_data.groupby("Description")["Quantity"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )
        fig, ax = plt.subplots()
        top.plot(kind="bar", ax=ax)
        ax.set_ylabel("Quantity")
        ax.tick_params(axis="x", rotation=45)
        st.pyplot(fig)
        plt.close(fig)
        # Graph 3: Country sales
        st.subheader("3. Country-wise Sales")
        country = (
            chart_data.groupby("Country")["Sales"]
            .sum()
            .sort_values(ascending=False)
            .head(5)
        )
        if len(country) > 0:
            fig, ax = plt.subplots()
            country.plot(kind="pie", autopct="%1.1f%%", ax=ax)
            ax.set_ylabel("")
            st.pyplot(fig)
            plt.close(fig)
        # Graph 4: Quantity distribution
        st.subheader("4. Quantity Distribution")
        fig, ax = plt.subplots()
        ax.hist(
            chart_data["Quantity"].clip(
                lower=0,
                upper=chart_data["Quantity"].quantile(0.99)
            ),
            bins=30
        )
        ax.set_xlabel("Quantity")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)
        plt.close(fig)
        # Correlation
        st.subheader("Correlation Analysis")
        display_corr = results["correlation"]
        st.dataframe(display_corr)
        # Model
        st.subheader("Machine Learning Model")
        if st.button("Train Demand Model"):
            with st.spinner("Training model..."):
                demand_model = DemandModel()
                metrics = demand_model.train(data)
                demand_model.save()
                st.success("Model training completed!")
                st.write("Model Performance:")
                st.write("MAE:", round(metrics["MAE"], 4))
                st.write("RMSE:", round(metrics["RMSE"], 4))
                st.write("R2 Score:", round(metrics["R2 Score"], 4))
        # Download
        st.subheader("Download Cleaned Dataset")
        csv_data = data.to_csv(index=False)
        st.download_button(
            label="Download Cleaned CSV",
            data=csv_data,
            file_name="cleaned_retail_data.csv",
            mime="text/csv"
        )
    except Exception as error:
        st.error(f"An error occurred: {error}")
