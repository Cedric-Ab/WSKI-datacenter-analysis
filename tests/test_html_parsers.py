from unittest.mock import mock_open, patch
import unittest

import pandas as pd

import parsing.parse_datacenter as parse_datacenter
import parsing.parse_energy_prices as parse_energy_prices
import parsing.parse_gdp as parse_gdp
from parsing.html_table_parser import parse_html_table_rows


class HtmlParserTests(unittest.TestCase):
    def test_html_table_rows_normalize_cell_text_and_prefer_data_order(self):
        html = """
        <table>
            <tr>
                <th> Country &amp; region </th>
                <td><a href='/country/example'> Germany </a> <span>North</span></td>
                <td data-order='0.25'>25%</td>
            </tr>
        </table>
        """

        self.assertEqual(
            parse_html_table_rows(html),
            [["Country & region", "Germany North", "0.25"]],
        )

    def test_datacenter_parser_ignores_markup_attribute_order(self):
        html = """
        <tr data-index='0' class='country-row'>
            <td><a href='/country/example'>United States</a></td>
            <td class='right aligned'>12</td>
        </tr>
        """

        with patch.object(parse_datacenter, "open", mock_open(read_data=html), create=True):
            self.assertEqual(parse_datacenter.parse_raw_html_data(), [("United States", "12")])

    def test_worldometers_parser_uses_displayed_gdp_when_data_order_is_inconsistent(self):
        html = """
        <tr data-index='0' class='country-row' id='example'>
            <td>1</td>
            <td data-order='Germany' class='text-start'><a href='/country/example'>Germany</a></td>
            <td data-order='51155940000000000' class='numeric'>$5.12 trillion</td>
            <td class='numeric'>$5,115,594,000,000</td>
        </tr>
        """

        with patch.object(parse_gdp, "open", mock_open(read_data=html), create=True):
            df = parse_gdp.parse_worldometers()

        self.assertEqual(df[["country", "gdp"]].values.tolist(), [["Germany", 5115594000000]])

    def test_html_parsers_reject_empty_tables(self):
        with patch.object(parse_datacenter, "open", mock_open(read_data="<table></table>"), create=True):
            with self.assertRaisesRegex(ValueError, "No country and datacenter rows"):
                parse_datacenter.parse_raw_html_data()

        with patch.object(parse_gdp, "open", mock_open(read_data="<table></table>"), create=True):
            with self.assertRaisesRegex(ValueError, "No country and GDP rows"):
                parse_gdp.parse_worldometers()

    def test_statista_parser_finds_country_price_data_after_preamble(self):
        overview_sheet = pd.DataFrame([
            [None, "Report title", None],
            [None, "A metadata value", 123],
        ])
        data_sheet = pd.DataFrame([
            [None, "Section title", None],
            [None, "Germany", 0.25],
            [None, "France", 0.4],
        ])

        with patch.object(parse_energy_prices.pd, "read_excel",
                          return_value={"Overview": overview_sheet, "Daten": data_sheet}):
            df = parse_energy_prices.parse_statista()

        self.assertEqual(df[["country", "energy_price"]].values.tolist(),
                         [["Germany", 0.25], ["France", 0.4]])

    def test_worldbank_parser_finds_headers_and_latest_year(self):
        workbook_data = pd.DataFrame([
            ["World Bank data", None, None, None],
            ["country name", "country code", 2023, 2024],
            ["United States", "USA", 100, 200],
        ])

        with patch.object(parse_gdp.pd, "read_excel", return_value=workbook_data):
            df = parse_gdp.parse_worldbank()

        self.assertEqual(df[["country", "gdp"]].values.tolist(), [["United States", 200]])

    def test_kaggle_parser_accepts_case_and_whitespace_changes_in_headers(self):
        source_data = pd.DataFrame({" country ": ["Germany"], "gdp (full value) ": [4200]})

        with patch.object(parse_gdp.pd, "read_csv", return_value=source_data):
            df = parse_gdp.parse_kaggle()

        self.assertEqual(df[["country", "gdp"]].values.tolist(), [["Germany", 4200]])


if __name__ == "__main__":
    unittest.main()