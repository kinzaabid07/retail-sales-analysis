import unittest
import pandas as pd
from core.cleaning import DataCleaner
from core.analysis import DataAnalyzer
from core.loader import DatasetLoader
class TestRetailProject(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "InvoiceNo": ["1001", "1002", "1003"],
            "StockCode": ["A", "B", "A"],
            "Description": ["Product A", "Product B", "Product A"],
            "Quantity": [5, 10, 5],
            "InvoiceDate": [
                "2011-01-01",
                "2011-01-02",
                "2011-01-03"
            ],
            "UnitPrice": [2.0, 3.0, 2.0],
            "Country": ["UK", "France", "UK"]
        })
    def test_cleaning(self):
        cleaner = DataCleaner()
        result = cleaner.clean(self.data)
        self.assertEqual(len(result), 3)
        self.assertTrue("Sales" in result.columns)
        self.assertEqual(result["Sales"].iloc[0], 10.0)
    def test_analysis(self):
        cleaner = DataCleaner()
        result = cleaner.clean(self.data)
        analyzer = DataAnalyzer()
        summary = analyzer.summary(result)
        self.assertEqual(summary["Total Records"], 3)
        self.assertEqual(summary["Total Products"], 2)
    def test_loader(self):
        loader = DatasetLoader()
        large_data = pd.concat(
            [self.data] * 334,
            ignore_index=True
        )
        result = loader.load(large_data)
        self.assertGreaterEqual(len(result), 1000)
if __name__ == "__main__":
    unittest.main()
