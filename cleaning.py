
import pandas as pd

class DataCleaner:

    def clean(self, data):

        try:
            cleaned = data.copy()

            # Duplicate rows remove
            cleaned = cleaned.drop_duplicates()

            # Missing descriptions handle
            cleaned["Description"] = (
                cleaned["Description"].fillna("Unknown")
            )

            # Date conversion
            cleaned["InvoiceDate"] = pd.to_datetime(
                cleaned["InvoiceDate"],
                errors="coerce"
            )

            # Numeric columns conversion
            cleaned["Quantity"] = pd.to_numeric(
                cleaned["Quantity"], errors="coerce"
            )

            cleaned["UnitPrice"] = pd.to_numeric(
                cleaned["UnitPrice"], errors="coerce"
            )

            # Invalid values remove
            cleaned = cleaned.dropna(
                subset=["InvoiceDate", "Quantity", "UnitPrice"]
            )

            cleaned = cleaned[
                (cleaned["UnitPrice"] > 0) &
                (cleaned["Quantity"] != 0)
            ]

            # Sales calculate
            cleaned["Sales"] = (
                cleaned["Quantity"] * cleaned["UnitPrice"]
            )

            cleaned = cleaned.reset_index(drop=True)

            return cleaned

        except Exception as error:
            print("Cleaning error:", error)
            raise
