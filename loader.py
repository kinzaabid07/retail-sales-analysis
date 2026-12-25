
import pandas as pd

class DatasetLoader:

    REQUIRED_COLUMNS = [
        "InvoiceNo", "StockCode", "Description",
        "Quantity", "InvoiceDate", "UnitPrice", "Country"
    ]

    def load(self, source):

        try:
            data = pd.read_csv(source)

            if data.empty:
                raise ValueError("Dataset is empty")

            missing = [
                col for col in self.REQUIRED_COLUMNS
                if col not in data.columns
            ]

            if missing:
                raise ValueError(f"Missing columns: {missing}")

            if len(data) < 1000:
                raise ValueError("Dataset must have at least 1000 rows")

            return data

        except Exception as error:
            print("Dataset loading error:", error)
            raise
