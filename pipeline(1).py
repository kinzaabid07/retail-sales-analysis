import logging
from core.loader import DatasetLoader
from core.cleaning import DataCleaner
from core.analysis import DataAnalyzer
from core.model import DemandModel
logging.basicConfig(
    filename="reports/project.log",
    level=logging.INFO
)
class RetailPipeline:
    def __init__(self):
        self.loader = DatasetLoader()
        self.cleaner = DataCleaner()
        self.analyzer = DataAnalyzer()
        self.model = DemandModel()
    def run(self, source):
        try:
            logging.info("Project started")
            raw_data = self.loader.load(source)
            cleaned_data = self.cleaner.clean(raw_data)
            results = {
                "cleaned_data": cleaned_data,
                "summary": self.analyzer.summary(cleaned_data),
                "top_products": self.analyzer.top_products(cleaned_data),
                "country_sales": self.analyzer.country_sales(cleaned_data),
                "monthly_sales": self.analyzer.monthly_sales(cleaned_data),
                "correlation": self.analyzer.correlation(cleaned_data),
                "outliers": self.analyzer.outlier_summary(cleaned_data)
            }
            logging.info("Project completed successfully")
            return results
        except Exception as error:
            logging.exception("Pipeline failed")
            raise
