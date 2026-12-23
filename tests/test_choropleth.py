import unittest
import math

import pandas as pd
from plotly.graph_objects import Figure

from analysis.choropleth import create_choropleth
from analysis.choropleth.common import (
    datacenter_choropleth_parameters,
    energy_price_choropleth_parameters,
    gdp_choropleth_parameters,
)


class ChoroplethTests(unittest.TestCase):
    def test_individual_choropleth_parameter_helpers(self):
        self.assertEqual(datacenter_choropleth_parameters(), {
            "value_column": "datacenters",
            "log_scale": True,
            "title": "Number of datacenters by country",
            "labels": {"datacenters": "Number of datacenters"},
            "color_scale": "YlOrRd",
            "value_format": ",.0f",
        })
        self.assertEqual(energy_price_choropleth_parameters(), {
            "value_column": "energy_price",
            "title": "Electricity price by country (USD/kWh, 2021)",
            "labels": {"energy_price": "Energy price (USD/kWh)"},
            "color_scale": "YlOrRd",
            "value_format": ".3~f",
        })
        self.assertEqual(gdp_choropleth_parameters(), {
            "value_column": "gdp",
            "log_scale": True,
            "title": "GDP by country",
            "labels": {"gdp": "GDP"},
            "color_scale": "YlOrRd",
        })

    def test_creates_figure_from_raw_data_and_maps_fixed_country_column(self):
        data = pd.DataFrame({
            "country": [" Germany ", "France"],
            "gdp_usd": [4_000_000, 3_000_000],
            "iso3": ["XXX", "YYY"],
            "unrelated": ["secret one", "secret two"],
        })

        figure = create_choropleth(data, "gdp_usd")

        self.assertIsInstance(figure, Figure)
        self.assertEqual(list(figure.data[0].locations), ["DEU", "FRA"])
        self.assertEqual(list(figure.data[0].z), [4_000_000, 3_000_000])
        self.assertEqual(figure.layout.title.text, "Gdp Usd by country")
        self.assertEqual(figure.layout.coloraxis.colorbar.title.text, "")
        self.assertEqual(figure.data[0].customdata.tolist(), [
            ["Germany", 4_000_000],
            ["France", 3_000_000],
        ])
        self.assertNotIn("iso3", figure.data[0].hovertemplate)
        self.assertNotIn("unrelated", figure.data[0].hovertemplate)
        self.assertNotIn("secret", str(figure.data[0].customdata))
        self.assertEqual(data["country"].tolist(), [" Germany ", "France"])
        self.assertEqual(data["iso3"].tolist(), ["XXX", "YYY"])

    def test_rejects_data_missing_required_columns(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            create_choropleth(pd.DataFrame({"country": ["Germany"]}), "gdp")

        with self.assertRaisesRegex(ValueError, "missing required columns"):
            create_choropleth(pd.DataFrame({"country_name": ["Germany"], "gdp": [1]}), "gdp")

    def test_country_column_is_fixed_and_cannot_be_overridden(self):
        data = pd.DataFrame({"country": ["Germany"], "gdp": [1]})

        with self.assertRaises(TypeError):
            create_choropleth(data, "gdp", country_column="country_name")

    def test_rejects_data_without_mappable_values(self):
        data = pd.DataFrame({"country": [" ", "France"], "gdp": [1, None]})

        with self.assertRaisesRegex(ValueError, "No countries with valid choropleth values"):
            create_choropleth(data, "gdp")

    def test_log_scale_transforms_non_negative_values_and_keeps_default_linear(self):
        data = pd.DataFrame({"country": ["Germany", "France"], "value": [0, 9]})

        linear_result = create_choropleth(data, "value")
        log_result = create_choropleth(data, "value", log_scale=True)

        self.assertEqual(list(linear_result.data[0].z), [0, 9])
        self.assertEqual(list(log_result.data[0].z)[0], 0)
        self.assertAlmostEqual(list(log_result.data[0].z)[1], math.log1p(9))
        self.assertEqual(log_result.data[0].customdata[:, 1].tolist(), [0, 9])
        self.assertEqual(data["value"].tolist(), [0, 9])

    def test_log_scale_colorbar_shows_original_values(self):
        data = pd.DataFrame({"country": ["Germany", "France"], "value": [0, 9]})

        figure = create_choropleth(data, "value", log_scale=True)
        colorbar = figure.layout.coloraxis.colorbar

        self.assertEqual(colorbar.tickmode, "array")
        self.assertEqual(list(colorbar.ticktext), ["0", "1", "9"])
        self.assertEqual(list(colorbar.tickvals), [0, math.log1p(1), math.log1p(9)])

    def test_log_scale_colorbar_uses_value_format_without_changing_positions(self):
        data = pd.DataFrame({"country": ["Germany", "France"], "value": [0, 9]})

        figure = create_choropleth(data, "value", log_scale=True, value_format=".2f")
        colorbar = figure.layout.coloraxis.colorbar

        self.assertEqual(list(colorbar.ticktext), ["0.00", "1.00", "9.00"])
        self.assertEqual(list(colorbar.tickvals), [0, math.log1p(1), math.log1p(9)])
        self.assertEqual(list(figure.data[0].z), [0, math.log1p(9)])

    def test_log_scale_colorbar_trims_trailing_zeroes(self):
        data = pd.DataFrame({"country": ["Germany", "France"], "value": [0, 2.5]})

        figure = create_choropleth(data, "value", log_scale=True, value_format=".3~f")

        self.assertEqual(list(figure.layout.coloraxis.colorbar.ticktext), ["0", "1", "2.5"])

    def test_log_scale_colorbar_ticks_are_spaced_for_wide_ranges(self):
        data = pd.DataFrame({
            "country": ["Germany", "France"],
            "gdp": [7_000_000, 30_861_300_000_000],
        })

        figure = create_choropleth(data, "gdp", log_scale=True)
        colorbar = figure.layout.coloraxis.colorbar
        tick_positions = list(colorbar.tickvals)
        minimum_spacing = (tick_positions[-1] - tick_positions[0]) * 0.1

        self.assertTrue(all(
            next_position - position >= minimum_spacing
            for position, next_position in zip(tick_positions, tick_positions[1:])
        ))
        self.assertEqual(list(figure.data[0].z), [
            math.log1p(7_000_000),
            math.log1p(30_861_300_000_000),
        ])

    def test_linear_colorbar_uses_value_format_without_changing_values(self):
        data = pd.DataFrame({"country": ["Germany", "France"], "value": [1.23456, 9.87654]})

        figure = create_choropleth(data, "value", value_format=".2f")

        self.assertEqual(figure.layout.coloraxis.colorbar.tickformat, ".2f")
        self.assertEqual(list(figure.data[0].z), [1.23456, 9.87654])

    def test_log_scale_rejects_negative_values(self):
        data = pd.DataFrame({"country": ["Germany"], "value": [-1]})

        with self.assertRaisesRegex(ValueError, "must be non-negative"):
            create_choropleth(data, "value", log_scale=True)

    def test_log_scale_rejects_non_numeric_values(self):
        data = pd.DataFrame({"country": ["Germany"], "value": ["unknown"]})

        with self.assertRaisesRegex(ValueError, "must be numeric"):
            create_choropleth(data, "value", log_scale=True)

    def test_labels_and_value_format_only_affect_presentation(self):
        data = pd.DataFrame({"country": ["Germany"], "datacenters": [1234]})

        figure = create_choropleth(
            data,
            "datacenters",
            log_scale=True,
            labels={"datacenters": "Data Centers"},
            value_format=",.0f",
        )

        self.assertEqual(figure.layout.title.text, "Data Centers by country")
        self.assertEqual(figure.layout.coloraxis.colorbar.title.text, "")
        self.assertAlmostEqual(list(figure.data[0].z)[0], math.log1p(1234))
        self.assertEqual(figure.data[0].customdata[0][1], 1234)
        self.assertIn("Data Centers: %{customdata[1]:,.0f}", figure.data[0].hovertemplate)

    def test_value_format_trims_trailing_zeroes_for_untransformed_metric(self):
        data = pd.DataFrame({"country": ["Germany"], "energy_price": [1.23456]})

        figure = create_choropleth(data, "energy_price", value_format=".3~f")

        self.assertEqual(figure.data[0].customdata[0][1], 1.23456)
        self.assertIn("Energy Price: %{customdata[1]:.3~f}", figure.data[0].hovertemplate)
        self.assertEqual(figure.layout.coloraxis.colorbar.tickformat, ".3~f")


if __name__ == "__main__":
    unittest.main()