import math
import unittest
from unittest.mock import Mock

import pandas as pd
from plotly.graph_objects import Figure

from analysis import choropleth
from analysis.analysis_base import Analysis, PlottingCapability
from analysis.choropleth import ChoroplethAnalysis


class ChoroplethTests(unittest.TestCase):
    def calculate_figure(self, analysis):
        self.assertIsNone(analysis.calculate())
        self.assertIsNone(analysis.results)
        analysis.plot()
        return analysis._figure

    def test_analysis_stores_a_copy_of_input_data(self):
        data = pd.DataFrame({"country": ["Germany"], "value": [2]})

        analysis = ChoroplethAnalysis(data, "value")
        data.loc[0, "country"] = "France"
        data.loc[0, "value"] = 3

        self.assertIsNot(analysis.data, data)
        self.assertEqual(analysis.data.loc[0, "country"], "Germany")
        self.assertEqual(analysis.data.loc[0, "value"], 2)

    def test_prepare_choropleth_data_mutates_analysis_data(self):
        analysis = ChoroplethAnalysis(
            pd.DataFrame({"country": [" Germany ", "Atlantis"], "value": [2, 4]}),
            "value",
            log_scale=True,
        )

        analysis._prepare_choropleth_data()
        analysis._prepare_choropleth_data()

        self.assertEqual(analysis.data["country"].tolist(), ["Germany"])
        self.assertEqual(analysis.data["value_actual"].tolist(), [2])
        self.assertEqual(analysis.data["value"].tolist(), [math.log1p(2)])
        self.assertEqual(analysis.data["iso3"].tolist(), ["DEU"])

    def test_create_choropleth_figure_is_bound_to_analysis_instance(self):
        analysis = ChoroplethAnalysis(
            pd.DataFrame({"country": ["Germany"], "value": [2]}),
            "value",
        )

        self.assertIs(analysis._create_choropleth_figure.__self__, analysis)

    def test_analysis_uses_base_lifecycle_and_writes_html_with_run(self):
        data = pd.DataFrame({"country": ["Germany"], "value": [2]})
        analysis = ChoroplethAnalysis(data, "value", analysis_name="value_map")
        writer = Mock()

        self.assertIsInstance(analysis, Analysis)
        self.assertIsInstance(analysis, PlottingCapability)

        result = analysis.run(writer=writer)

        self.assertIsNone(result)
        self.assertIsNone(analysis.results)
        self.assertIsNone(analysis._get_result_state())
        self.assertEqual(list(analysis._figure.data[0].locations), ["DEU"])
        writer.write_plotly_html.assert_called_once()
        artifact_name, written_figure = writer.write_plotly_html.call_args.args
        self.assertEqual(artifact_name, "value_map.choropleth")
        self.assertIsInstance(written_figure, Figure)
        self.assertEqual(list(written_figure.data[0].z), [2])

    def test_standalone_create_choropleth_function_is_not_exposed(self):
        self.assertFalse(hasattr(choropleth, "create_choropleth"))

    def test_individual_choropleth_parameter_helpers(self):
        self.assertEqual(ChoroplethAnalysis.datacenter_parameters(), {
            "value_column": "datacenters",
            "log_scale": True,
            "title": "Number of datacenters by country",
            "labels": {"datacenters": "Number of datacenters"},
            "color_scale": "YlOrRd",
            "value_format": ",.0f",
        })
        self.assertEqual(ChoroplethAnalysis.energy_price_parameters(), {
            "value_column": "energy_price",
            "title": "Electricity price by country (USD/kWh, 2021)",
            "labels": {"energy_price": "Energy price (USD/kWh)"},
            "color_scale": "YlOrRd",
            "value_format": ".3~f",
        })
        self.assertEqual(ChoroplethAnalysis.gdp_parameters(), {
            "value_column": "gdp",
            "log_scale": True,
            "title": "GDP by country (USD billions)",
            "labels": {"gdp": "GDP (USD billions)"},
            "color_scale": "YlOrRd",
            "value_format": ",.3~f",
            "display_divisor": 1_000_000_000,
        })

    def test_choropleth_functions_are_class_methods_not_module_functions(self):
        module_functions = {
            "_prepare_choropleth_data",
            "_log_colorbar_ticks",
            "_create_choropleth_figure",
            "datacenter_parameters",
            "energy_price_parameters",
            "gdp_parameters",
        }

        self.assertTrue(all(not hasattr(choropleth, name) for name in module_functions))
        self.assertTrue(all(hasattr(ChoroplethAnalysis, name) for name in module_functions))

    def test_creates_figure_from_raw_data_and_maps_fixed_country_column(self):
        data = pd.DataFrame({
            "country": [" Germany ", "France"],
            "gdp_usd": [4_000_000, 3_000_000],
            "iso3": ["XXX", "YYY"],
            "unrelated": ["secret one", "secret two"],
        })

        figure = self.calculate_figure(ChoroplethAnalysis(data, "gdp_usd"))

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
            ChoroplethAnalysis(pd.DataFrame({"country": ["Germany"]}), "gdp").calculate()

        with self.assertRaisesRegex(ValueError, "missing required columns"):
            ChoroplethAnalysis(pd.DataFrame({"country_name": ["Germany"], "gdp": [1]}), "gdp").calculate()

    def test_country_column_is_fixed_and_cannot_be_overridden(self):
        data = pd.DataFrame({"country": ["Germany"], "gdp": [1]})

        with self.assertRaises(TypeError):
            ChoroplethAnalysis(data, "gdp", country_column="country_name")

    def test_rejects_data_without_mappable_values(self):
        data = pd.DataFrame({"country": [" ", "France"], "gdp": [1, None]})

        with self.assertRaisesRegex(ValueError, "No countries with valid choropleth values"):
            ChoroplethAnalysis(data, "gdp").calculate()

    def test_log_scale_transforms_non_negative_values_and_keeps_default_linear(self):
        data = pd.DataFrame({"country": ["Germany", "France"], "value": [0, 9]})

        linear_result = self.calculate_figure(ChoroplethAnalysis(data, "value"))
        log_result = self.calculate_figure(ChoroplethAnalysis(data, "value", log_scale=True))

        self.assertEqual(list(linear_result.data[0].z), [0, 9])
        self.assertEqual(list(log_result.data[0].z)[0], 0)
        self.assertAlmostEqual(list(log_result.data[0].z)[1], math.log1p(9))
        self.assertEqual(log_result.data[0].customdata[:, 1].tolist(), [0, 9])
        self.assertEqual(data["value"].tolist(), [0, 9])

    def test_log_scale_colorbar_shows_original_values(self):
        data = pd.DataFrame({"country": ["Germany", "France"], "value": [0, 9]})

        figure = self.calculate_figure(ChoroplethAnalysis(data, "value", log_scale=True))
        colorbar = figure.layout.coloraxis.colorbar

        self.assertEqual(colorbar.tickmode, "array")
        self.assertEqual(list(colorbar.ticktext), ["0", "1", "9"])
        self.assertEqual(list(colorbar.tickvals), [0, math.log1p(1), math.log1p(9)])

    def test_gdp_choropleth_displays_billions_without_changing_color_scale(self):
        data = pd.DataFrame({
            "country": ["Germany", "France"],
            "gdp": [4_000_000_000_000, 3_000_000_000],
        })

        figure = self.calculate_figure(ChoroplethAnalysis(
            data,
            **ChoroplethAnalysis.gdp_parameters(),
        ))

        self.assertEqual(list(figure.data[0].z), [
            math.log1p(4_000_000_000_000),
            math.log1p(3_000_000_000),
        ])
        self.assertEqual(figure.data[0].customdata[:, 1].tolist(), [4000, 3])
        self.assertIn("GDP (USD billions): %{customdata[1]:,.3~f}", figure.data[0].hovertemplate)
        self.assertEqual(
            list(figure.layout.coloraxis.colorbar.ticktext),
            ["3", "10", "100", "1,000", "4,000"],
        )
        self.assertEqual(
            list(figure.layout.coloraxis.colorbar.tickvals),
            [math.log1p(value) for value in [3_000_000_000, 10_000_000_000,
                                             100_000_000_000, 1_000_000_000_000,
                                             4_000_000_000_000]],
        )

    def test_log_scale_colorbar_uses_value_format_without_changing_positions(self):
        data = pd.DataFrame({"country": ["Germany", "France"], "value": [0, 9]})

        figure = self.calculate_figure(
            ChoroplethAnalysis(data, "value", log_scale=True, value_format=".2f"),
        )
        colorbar = figure.layout.coloraxis.colorbar

        self.assertEqual(list(colorbar.ticktext), ["0.00", "1.00", "9.00"])
        self.assertEqual(list(colorbar.tickvals), [0, math.log1p(1), math.log1p(9)])
        self.assertEqual(list(figure.data[0].z), [0, math.log1p(9)])

    def test_log_scale_colorbar_trims_trailing_zeroes(self):
        data = pd.DataFrame({"country": ["Germany", "France"], "value": [0, 2.5]})

        figure = self.calculate_figure(
            ChoroplethAnalysis(data, "value", log_scale=True, value_format=".3~f"),
        )

        self.assertEqual(list(figure.layout.coloraxis.colorbar.ticktext), ["0", "1", "2.5"])

    def test_log_scale_colorbar_ticks_are_spaced_for_wide_ranges(self):
        data = pd.DataFrame({
            "country": ["Germany", "France"],
            "gdp": [7_000_000, 30_861_300_000_000],
        })

        figure = self.calculate_figure(ChoroplethAnalysis(data, "gdp", log_scale=True))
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

        figure = self.calculate_figure(ChoroplethAnalysis(data, "value", value_format=".2f"))

        self.assertEqual(figure.layout.coloraxis.colorbar.tickformat, ".2f")
        self.assertEqual(list(figure.data[0].z), [1.23456, 9.87654])

    def test_log_scale_rejects_negative_values(self):
        data = pd.DataFrame({"country": ["Germany"], "value": [-1]})

        with self.assertRaisesRegex(ValueError, "must be non-negative"):
            ChoroplethAnalysis(data, "value", log_scale=True).calculate()

    def test_log_scale_rejects_non_numeric_values(self):
        data = pd.DataFrame({"country": ["Germany"], "value": ["unknown"]})

        with self.assertRaisesRegex(ValueError, "must be numeric"):
            ChoroplethAnalysis(data, "value", log_scale=True).calculate()

    def test_labels_and_value_format_only_affect_presentation(self):
        data = pd.DataFrame({"country": ["Germany"], "datacenters": [1234]})

        figure = self.calculate_figure(ChoroplethAnalysis(
            data,
            "datacenters",
            log_scale=True,
            labels={"datacenters": "Data Centers"},
            value_format=",.0f",
        ))

        self.assertEqual(figure.layout.title.text, "Data Centers by country")
        self.assertEqual(figure.layout.coloraxis.colorbar.title.text, "")
        self.assertAlmostEqual(list(figure.data[0].z)[0], math.log1p(1234))
        self.assertEqual(figure.data[0].customdata[0][1], 1234)
        self.assertIn("Data Centers: %{customdata[1]:,.0f}", figure.data[0].hovertemplate)

    def test_value_format_trims_trailing_zeroes_for_untransformed_metric(self):
        data = pd.DataFrame({"country": ["Germany"], "energy_price": [1.23456]})

        figure = self.calculate_figure(
            ChoroplethAnalysis(data, "energy_price", value_format=".3~f"),
        )

        self.assertEqual(figure.data[0].customdata[0][1], 1.23456)
        self.assertIn("Energy Price: %{customdata[1]:.3~f}", figure.data[0].hovertemplate)
        self.assertEqual(figure.layout.coloraxis.colorbar.tickformat, ".3~f")


if __name__ == "__main__":
    unittest.main()