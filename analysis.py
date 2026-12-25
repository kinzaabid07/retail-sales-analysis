class DataAnalyzer:
    def summary(self, data):
        return {
            "Total Records": len(data),
            "Total Sales": round(data["Sales"].sum(), 2),
            "Total Products": data["StockCode"].nunique(),
            "Total Countries": data["Country"].nunique(),
            "Average Sales": round(data["Sales"].mean(), 2)
        }
    def top_products(self, data):
        return (
            data.groupby("Description")["Quantity"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )
    def country_sales(self, data):
        return (
            data.groupby("Country")["Sales"]
            .sum()
            .sort_values(ascending=False)
        )
    def monthly_sales(self, data):
        return (
            data.groupby(
                data["InvoiceDate"].dt.to_period("M")
            )["Sales"].sum()
        )
    def correlation(self, data):
        return data[
            ["Quantity", "UnitPrice", "Sales"]
        ].corr()
    def outlier_summary(self, data):
        q1 = data["Quantity"].quantile(0.25)
        q3 = data["Quantity"].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = (
            (data["Quantity"] < lower) |
            (data["Quantity"] > upper)
        ).sum()
        return {
            "Lower Limit": lower,
            "Upper Limit": upper,
            "Outlier Count": int(count)
        }
