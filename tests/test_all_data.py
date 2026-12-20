import unittest
import warnings
from unittest.mock import patch

import pandas as pd

from data_analysis import all_data


class AllDataTests(unittest.TestCase):
    def setUp(self):
        self.datacenters = pd.DataFrame({
            "country_code": ["DE", "FR"],
            "country": ["Germany", "France"],
            "datacenters": [8, 2],
        })
        self.energy_prices = pd.DataFrame({
            "country_code": ["DE", "FR", "IT", "ES"],
            "country": ["Germany", "France", "Italy", "Spain"],
            "energy_price": [0.3, 0.2, 0.4, 0.5],
        })
        self.gdp = pd.DataFrame({
            "country_code": ["DE", "FR", "IT", "ES", "PT"],
            "country": ["Germany", "France", "Italy", "Spain", "Portugal"],
            "gdp": [100, 200, 300, None, 500],
        })

    def get_data(self, datacenters=None, energy_prices=None, gdp=None):
        frames = (
            self.datacenters if datacenters is None else datacenters,
            self.energy_prices if energy_prices is None else energy_prices,
            self.gdp if gdp is None else gdp,
        )
        with patch.object(all_data, "_fetch_all_data", return_value=frames):
            return all_data.get_all_data()

    def test_merger_accepts_data_frames_without_fetching(self):
        with warnings.catch_warnings(), patch.object(all_data, "_fetch_all_data") as fetch:
            warnings.simplefilter("ignore")
            result = all_data.AllDataMerger(
                self.datacenters,
                self.energy_prices,
                self.gdp,
            ).merge()

        fetch.assert_not_called()
        self.assertEqual(result["country_code"].tolist(), ["DE", "FR", "IT"])

    def test_merger_fetches_defaults_for_omitted_data_frames(self):
        frames = (self.datacenters, self.energy_prices, self.gdp)
        with warnings.catch_warnings(), patch.object(
                all_data, "_fetch_all_data", return_value=frames) as fetch:
            warnings.simplefilter("ignore")
            result = all_data.AllDataMerger(df_datacenters=self.datacenters).merge()

        fetch.assert_called_once_with()
        self.assertEqual(result["country_code"].tolist(), ["DE", "FR", "IT"])

    def test_merges_by_country_code_and_preserves_missing_datacenter_as_unknown(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = self.get_data()

        self.assertEqual(result["country_code"].tolist(), ["DE", "FR", "IT"])
        self.assertEqual(result["country"].tolist(), ["Germany", "France", "Italy"])
        self.assertFalse(any(
            column.startswith("country_") and column != "country_code"
            for column in result.columns
        ))
        self.assertEqual(result.loc[result["country_code"] == "DE", "energy_price"].item(), 0.3)
        self.assertTrue(pd.isna(result.loc[result["country_code"] == "IT", "datacenters"].item()))

    def test_rejects_unnormalized_country_names(self):
        energy_prices = self.energy_prices.copy()
        energy_prices.loc[0, "country"] = "Deutschland"

        with self.assertRaisesRegex(ValueError, "energy prices.*unnormalized country names.*Deutschland"):
            self.get_data(energy_prices=energy_prices)

    def test_reports_countries_excluded_for_missing_analysis_values(self):
        with self.assertWarnsRegex(UserWarning, r"Excluded 2 countries.*energy_price: 1.*gdp: 1"):
            result = self.get_data()

        self.assertEqual(set(result["country_code"]), {"DE", "FR", "IT"})

    def test_reports_excluded_countries_by_missing_dataset(self):
        excluded = all_data.AllDataMerger(
            self.datacenters,
            self.energy_prices,
            self.gdp,
        ).get_excluded_countries()

        self.assertEqual(excluded, {
            "energy_price": ["Portugal"],
            "gdp": ["Spain"],
        })

    def test_reports_country_for_each_missing_required_dataset(self):
        energy_prices = self.energy_prices.copy()
        energy_prices.loc[energy_prices["country_code"] == "IT", "energy_price"] = None

        excluded = all_data.AllDataMerger(
            self.datacenters,
            energy_prices,
            self.gdp,
        ).get_excluded_countries()

        self.assertEqual(excluded["energy_price"], ["Italy", "Portugal"])
        self.assertEqual(excluded["gdp"], ["Spain"])

    def test_reports_excluded_countries_that_had_datacenters(self):
        datacenters = pd.concat([
            self.datacenters,
            pd.DataFrame({
                "country_code": ["IT", "ES"],
                "country": ["Italy", "Spain"],
                "datacenters": [3, 0],
            }),
        ], ignore_index=True)
        energy_prices = self.energy_prices.copy()
        energy_prices.loc[energy_prices["country_code"] == "IT", "energy_price"] = None

        excluded = all_data.AllDataMerger(
            datacenters,
            energy_prices,
            self.gdp,
        ).get_excluded_countries_with_datacenters()

        self.assertEqual(excluded, ["Italy"])

    def test_builds_merge_report_with_all_missing_fields_and_datacenter_presence(self):
        datacenters = pd.concat([
            self.datacenters,
            pd.DataFrame({
                "country_code": ["IT", "ES"],
                "country": ["Italy", "Spain"],
                "datacenters": [3, 0],
            }),
        ], ignore_index=True)
        energy_prices = self.energy_prices.copy()
        energy_prices.loc[energy_prices["country_code"] == "IT", "energy_price"] = None
        gdp = self.gdp.copy()
        gdp.loc[gdp["country_code"] == "IT", "gdp"] = None

        report = all_data.AllDataMerger(
            datacenters,
            energy_prices,
            gdp,
        ).get_merge_report()

        self.assertEqual(report["required_fields"], ["energy_price", "gdp"])
        self.assertEqual(report["missing_required_fields"], {
            "energy_price": {"count": 2, "countries": ["Italy", "Portugal"]},
            "gdp": {"count": 2, "countries": ["Spain", "Italy"]},
        })
        self.assertEqual(report["excluded_country_count"], 3)
        self.assertEqual(report["excluded_countries"], [
            {
                "country": "Italy",
                "missing_fields": ["energy_price", "gdp"],
                "has_datacenters": True,
            },
            {
                "country": "Portugal",
                "missing_fields": ["energy_price"],
                "has_datacenters": False,
            },
            {
                "country": "Spain",
                "missing_fields": ["gdp"],
                "has_datacenters": False,
            },
        ])
        self.assertEqual(report["excluded_countries_with_datacenters"], {
            "count": 1,
            "countries": ["Italy"],
        })

    def test_rejects_missing_country_codes(self):
        datacenters = self.datacenters.copy()
        datacenters.loc[0, "country_code"] = None

        with self.assertRaisesRegex(ValueError, "datacenters.*missing country_code"):
            self.get_data(datacenters=datacenters)

    def test_rejects_duplicate_country_codes(self):
        datacenters = pd.concat([self.datacenters, self.datacenters.iloc[[0]]], ignore_index=True)

        with self.assertRaisesRegex(ValueError, "datacenters.*duplicate country_code"):
            self.get_data(datacenters=datacenters)


if __name__ == "__main__":
    unittest.main()