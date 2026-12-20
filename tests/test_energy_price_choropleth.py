import unittest
import sys
import types
from unittest.mock import Mock, patch

import pandas as pd

from analysis.choropleth.energy_price_choropleth import (
    create_energy_price_choropleth,
    prepare_energy_price_data,
)


class EnergyPriceChoroplethTests(unittest.TestCase):
    def test_prepares_iso3_locations_and_drops_missing_prices(self):
        data = pd.DataFrame({
            "country": ["Germany", "Kosovo", "France", None],
            "energy_price": [0.3, 0.2, None, 0.1],
        })

        result = prepare_energy_price_data(data)

        self.assertEqual(result["country"].tolist(), ["Germany", "Kosovo"])
        self.assertEqual(result["iso3"].tolist(), ["DEU", "XKX"])
        self.assertEqual(result["energy_price"].tolist(), [0.3, 0.2])

    def test_rejects_data_missing_required_columns(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            prepare_energy_price_data(pd.DataFrame({"country": ["Germany"]}))

    def test_create_uses_prepared_data_without_preparing_again(self):
        data = pd.DataFrame({"country": ["Germany"], "energy_price": [0.3]})
        prepared_data = prepare_energy_price_data(data)
        plotly_express = types.ModuleType("plotly.express")
        plotly_express.choropleth = Mock()
        plotly = types.ModuleType("plotly")
        plotly.express = plotly_express

        with patch.dict(sys.modules, {
            "plotly": plotly,
            "plotly.express": plotly_express,
        }):
            create_energy_price_choropleth(prepared_data)

        plotted_data = plotly_express.choropleth.call_args.args[0]
        self.assertEqual(plotted_data["energy_price"].tolist(), [0.3])
        self.assertEqual(
            plotly_express.choropleth.call_args.kwargs["hover_data"],
            {"iso3": False, "energy_price": ":.3f"},
        )


if __name__ == "__main__":
    unittest.main()