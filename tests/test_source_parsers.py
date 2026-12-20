from unittest.mock import mock_open, patch
from pathlib import Path
import unittest

import pandas as pd

import datacenters.parse_datacenter as parse_datacenter
import energy_prices.parse_energy_prices as parse_energy_prices
import gdp.parse_gdp as parse_gdp


class DatacenterParserTests(unittest.TestCase):
    def test_source_data_files_live_in_the_data_directory(self):
        paths = [
            parse_datacenter.path_raw_data,
            parse_energy_prices.path_raw_data_bestbroad_banddeals,
            parse_energy_prices.path_raw_data_statista,
            parse_gdp.path_raw_data_kaggle,
            parse_gdp.path_raw_data_worldbank,
            parse_gdp.path_raw_data_worldometers,
        ]

        for path in paths:
            with self.subTest(path=path):
                self.assertEqual(Path(path).parent.parent.name, "data")
                self.assertTrue(Path(path).is_file())

    def test_get_data_normalizes_country_names_and_counts(self):
        html = """
        <table>
            <tr><td>Deutschland</td><td>8</td></tr>
            <tr><td>USA</td><td>15</td></tr>
        </table>
        """

        with patch.object(parse_datacenter, "open", mock_open(read_data=html), create=True):
            df = parse_datacenter.get_data()

        self.assertEqual(df.columns.tolist(), ["country_code", "country", "datacenters"])
        self.assertEqual(
            df.values.tolist(),
            [["DE", "Germany", 8], ["US", "United States", 15]],
        )

    def test_data_to_df_rejects_non_integer_counts(self):
        with self.assertRaises((TypeError, ValueError)):
            parse_datacenter.data_to_df([("Germany", "many")])


class EnergyPriceParserTests(unittest.TestCase):
    def test_bestbroad_banddeals_finds_headers_and_coerces_prices(self):
        workbook_data = pd.DataFrame([
            ["Source report", None, None],
            [" Country Name ", "Country Code", "Average Price of 1KW/H (USD)"],
            ["Deutschland", "DE", "0.31"],
            ["France", "FR", "not available"],
        ])

        with patch.object(parse_energy_prices.pd, "read_excel", return_value=workbook_data):
            df = parse_energy_prices.parse_bestbroad_banddeals()

        self.assertEqual(df.columns.tolist(), ["country_code", "country", "energy_price"])
        self.assertEqual(df.values.tolist(), [["DE", "Germany", 0.31]])

    def test_bestbroad_banddeals_rejects_missing_headers(self):
        workbook_data = pd.DataFrame([["Country", "Price"], ["Germany", 0.3]])

        with patch.object(parse_energy_prices.pd, "read_excel", return_value=workbook_data):
            with self.assertRaisesRegex(ValueError, "headers were not found"):
                parse_energy_prices.parse_bestbroad_banddeals()

    def test_bestbroad_banddeals_rejects_no_valid_rows(self):
        workbook_data = pd.DataFrame([
            ["Country Name", "Country Code", "Average Price of 1KW/H (USD)"],
            ["Germany", "DE", "not a price"],
        ])

        with patch.object(parse_energy_prices.pd, "read_excel", return_value=workbook_data):
            with self.assertRaisesRegex(ValueError, "No country and energy price rows"):
                parse_energy_prices.parse_bestbroad_banddeals()

    def test_statista_rejects_workbooks_without_country_price_pairs(self):
        workbook_data = {"Overview": pd.DataFrame([["Report title", None], ["Metadata", "n/a"]])}

        with patch.object(parse_energy_prices.pd, "read_excel", return_value=workbook_data):
            with self.assertRaisesRegex(ValueError, "No country and energy price rows"):
                parse_energy_prices.parse_statista()


class GdpParserTests(unittest.TestCase):
    def test_kaggle_rejects_missing_required_columns(self):
        source_data = pd.DataFrame({"Name": ["Germany"], "GDP": [100]})

        with patch.object(parse_gdp.pd, "read_csv", return_value=source_data):
            with self.assertRaisesRegex(ValueError, "must contain Country and GDP"):
                parse_gdp.parse_kaggle()

    def test_worldbank_country_year_selection_ignores_aggregate_rows(self):
        workbook_data = pd.DataFrame([
            ["World Bank data", None, None, None, None],
            ["Country Name", "Country Code", 2022, 2023, 2024],
            ["Germany", "DEU", 100, 200, None],
            ["World", "WLD", 1000, 2000, 3000],
        ])

        with patch.object(parse_gdp.pd, "read_excel", return_value=workbook_data):
            df = parse_gdp.parse_worldbank()

        self.assertEqual(df[["country", "country_code", "gdp"]].values.tolist(),
                         [["Germany", "DE", 200]])

    def test_worldbank_rejects_workbook_without_headers(self):
        workbook_data = pd.DataFrame([["Country", "Code", 2024], ["Germany", "DEU", 200]])

        with patch.object(parse_gdp.pd, "read_excel", return_value=workbook_data):
            with self.assertRaisesRegex(ValueError, "missing the Country Name and Country Code headers"):
                parse_gdp.parse_worldbank()

    def test_worldbank_rejects_workbook_without_year_columns(self):
        workbook_data = pd.DataFrame([
            ["Country Name", "Country Code", "Indicator"],
            ["Germany", "DEU", 200],
        ])

        with patch.object(parse_gdp.pd, "read_excel", return_value=workbook_data):
            with self.assertRaisesRegex(ValueError, "does not contain year columns"):
                parse_gdp.parse_worldbank()

    def test_worldbank_rejects_year_columns_without_gdp_values(self):
        workbook_data = pd.DataFrame([
            ["Country Name", "Country Code", 2024],
            ["Germany", "DEU", "not available"],
        ])

        with patch.object(parse_gdp.pd, "read_excel", return_value=workbook_data):
            with self.assertRaisesRegex(ValueError, "does not contain GDP values"):
                parse_gdp.parse_worldbank()

    def test_worldometers_rejects_rows_without_numeric_gdp(self):
        html = """
        <tr><td>1</td><td>Germany</td><td>not available</td></tr>
        """

        with patch.object(parse_gdp, "open", mock_open(read_data=html), create=True):
            with self.assertRaisesRegex(ValueError, "No numeric GDP values"):
                parse_gdp.parse_worldometers()


if __name__ == "__main__":
    unittest.main()