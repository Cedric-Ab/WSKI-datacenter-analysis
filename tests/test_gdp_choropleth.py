import unittest

import pandas as pd

from analysis.choropleth.gdp_choropleth import prepare_gdp_data


class GDPChoroplethTests(unittest.TestCase):
    def test_prepares_iso3_locations_and_drops_missing_gdp(self):
        data = pd.DataFrame({
            "country": ["Germany", "France", "Kosovo"],
            "gdp": [4_000_000, None, 1_000_000],
        })

        result = prepare_gdp_data(data)

        self.assertEqual(result["country"].tolist(), ["Germany", "Kosovo"])
        self.assertEqual(result["iso3"].tolist(), ["DEU", "XKX"])
        self.assertEqual(result["gdp"].tolist(), [4_000_000, 1_000_000])

    def test_rejects_data_missing_required_columns(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            prepare_gdp_data(pd.DataFrame({"country": ["Germany"]}))


if __name__ == "__main__":
    unittest.main()