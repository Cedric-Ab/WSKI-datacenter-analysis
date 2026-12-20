import unittest
import math
import sys
import types
from unittest.mock import Mock, patch

import pandas as pd

from analysis.choropleth.datacenter_choropleth import (
    create_datacenter_choropleth,
    prepare_datacenter_data,
)


class DatacenterChoroplethTests(unittest.TestCase):
    def test_prepares_iso3_locations_and_log_transforms_counts(self):
        data = pd.DataFrame({
            "country": ["Germany", "France", "Kosovo"],
            "datacenters": [521, None, 2],
        })

        result = prepare_datacenter_data(data)

        self.assertEqual(result["country"].tolist(), ["Germany", "Kosovo"])
        self.assertEqual(result["iso3"].tolist(), ["DEU", "XKX"])
        self.assertAlmostEqual(result["datacenters"].iloc[0], math.log1p(521))
        self.assertAlmostEqual(result["datacenters"].iloc[1], math.log1p(2))

    def test_rejects_data_missing_required_columns(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            prepare_datacenter_data(pd.DataFrame({"country": ["Germany"]}))

    def test_create_does_not_prepare_data_twice(self):
        data = pd.DataFrame({"country": ["Germany"], "datacenters": [521]})
        prepared_data = prepare_datacenter_data(data)
        plotly_express = types.ModuleType("plotly.express")
        plotly_express.choropleth = Mock()
        plotly = types.ModuleType("plotly")
        plotly.express = plotly_express

        with patch.dict(sys.modules, {
            "plotly": plotly,
            "plotly.express": plotly_express,
        }):
            create_datacenter_choropleth(prepared_data)

        plotted_data = plotly_express.choropleth.call_args.args[0]
        self.assertAlmostEqual(plotted_data["datacenters"].iloc[0], math.log1p(521))
        self.assertEqual(plotted_data["datacenters_actual"].iloc[0], 521)
        self.assertEqual(
            plotly_express.choropleth.call_args.kwargs["hover_data"],
            {
                "iso3": False,
                "datacenters": False,
                "datacenters_actual": ":,.0f",
            },
        )
        self.assertEqual(
            plotly_express.choropleth.call_args.kwargs["labels"]["datacenters_actual"],
            "Number of datacenters",
        )


if __name__ == "__main__":
    unittest.main()