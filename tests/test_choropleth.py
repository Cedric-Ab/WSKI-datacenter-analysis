import unittest
import math

import pandas as pd

from analysis.choropleth import prepare_choropleth_data


class ChoroplethTests(unittest.TestCase):
    def test_prepares_data_with_custom_country_and_value_columns(self):
        data = pd.DataFrame({
            "country_name": [" Germany ", "France", "Italy"],
            "gdp_usd": [4_000_000, 3_000_000, None],
        })

        result = prepare_choropleth_data(data, "gdp_usd", country_column="country_name")

        self.assertEqual(result["country_name"].tolist(), ["Germany", "France"])
        self.assertEqual(result["iso3"].tolist(), ["DEU", "FRA"])
        self.assertEqual(result["gdp_usd"].tolist(), [4_000_000, 3_000_000])

    def test_rejects_data_missing_required_columns(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            prepare_choropleth_data(pd.DataFrame({"country": ["Germany"]}), "gdp")

    def test_rejects_data_without_mappable_values(self):
        data = pd.DataFrame({"country": [" ", "France"], "gdp": [1, None]})

        with self.assertRaisesRegex(ValueError, "No countries with valid choropleth values"):
            prepare_choropleth_data(data, "gdp")

    def test_log_scale_transforms_non_negative_values_and_keeps_default_linear(self):
        data = pd.DataFrame({"country": ["Germany", "France"], "value": [0, 9]})

        linear_result = prepare_choropleth_data(data, "value")
        log_result = prepare_choropleth_data(data, "value", log_scale=True)

        self.assertEqual(linear_result["value"].tolist(), [0, 9])
        self.assertEqual(log_result["value"].iloc[0], 0)
        self.assertAlmostEqual(log_result["value"].iloc[1], math.log1p(9))
        self.assertEqual(log_result["value_actual"].tolist(), [0, 9])

    def test_log_scale_rejects_negative_values(self):
        data = pd.DataFrame({"country": ["Germany"], "value": [-1]})

        with self.assertRaisesRegex(ValueError, "must be non-negative"):
            prepare_choropleth_data(data, "value", log_scale=True)


if __name__ == "__main__":
    unittest.main()