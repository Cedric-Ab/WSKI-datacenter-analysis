"""Run the analysis and write its results bundle.

By default, CSV tables (the cleaned source data, merged data, and source
comparisons), JSON reports, evaluation PNGs, and standalone choropleth HTML
files are written directly to ``_results/``; pass ``output_root`` to ``main()``
to choose another location.
The latest bundle stays at that root, while a later successful run archives
the previous bundle and its manifest under ``<output_root>/<run_id>/``.
"""

import math
from dataclasses import asdict
from numbers import Integral, Real

from analysis import bivariate
from analysis import univariate_analysis
from analysis.choropleth import (
    datacenter_choropleth,
    energy_price_choropleth,
    gdp_choropleth,
)
from analysis.country_dataset import CountryDatasetBuilder
from parsing import parse_datacenter
from parsing import parse_energy_prices
from parsing import parse_gdp
from shared_utils.results import ResultsWriter, InteractiveResultsWriter, FileResultsWriter, CompositeResultsWriter


class MainRunner:
    def __init__(self, result_writer: ResultsWriter):
        self.result_writer: ResultsWriter = result_writer

    @staticmethod
    def _json_safe(value):
        if isinstance(value, dict):
            return {key: MainRunner._json_safe(item) for key, item in value.items()}
        if isinstance(value, list):
            return [MainRunner._json_safe(item) for item in value]
        if isinstance(value, Integral):
            return int(value)
        if isinstance(value, Real):
            numeric_value = float(value)
            return numeric_value if math.isfinite(numeric_value) else None
        return value

    @staticmethod
    def _calculate_and_save_analysis(dataframe, x_axis, y_axis, regression_method, name, results):
        analysis = bivariate.BivariateAnalysis(dataframe, x_axis, y_axis)
        analysis_results = analysis.calculate(regression_method=regression_method)
        analysis.plot()
        figure = bivariate.plt.gcf()
        try:
            results.write_matplotlib_png(name, figure)
        finally:
            bivariate.plt.close(figure)
        return MainRunner._json_safe(asdict(analysis_results))

    @classmethod
    def run_evaluations(cls, dataframe, results):
        return {
            "datacenters_vs_energy_price": cls._calculate_and_save_analysis(
                dataframe,
                bivariate.AxisSpec("datacenters", scale="log", regression_scale="log"),
                bivariate.AxisSpec("energy_price"),
                "theil_sen",
                "datacenters_vs_energy_price",
                results,
            ),
            "datacenters_vs_gdp": cls._calculate_and_save_analysis(
                dataframe,
                bivariate.AxisSpec("datacenters", scale="log", regression_scale="log"),
                bivariate.AxisSpec("gdp", scale="log", regression_scale="log"),
                "theil_sen",
                "datacenters_vs_gdp",
                results,
            ),
        }

    @classmethod
    def _run_source_comparison(cls, dataframe, x_column, y_column, name, results):
        results.write_dataframe(f"{name}_source_comparison", dataframe)
        comparison_results = cls._calculate_and_save_analysis(
            dataframe.dropna(subset=[x_column, y_column]),
            x_column,
            y_column,
            None,
            f"{name}_source_comparison",
            results,
        )
        return {
            "x_column": x_column,
            "y_column": y_column,
            **comparison_results,
        }

    @classmethod
    def _collect_source_comparisons(cls, results):
        energy_price_data = parse_energy_prices.merged_data_sets()
        gdp_data = parse_gdp.merged_data_sets()
        return {
            "energy_price": cls._run_source_comparison(
                energy_price_data,
                "energy_price_bb",
                "energy_price_statista",
                "energy_price",
                results,
            ),
            "gdp": cls._run_source_comparison(
                gdp_data,
                "gdp_kaggle",
                "gdp_worldbank",
                "gdp",
                results,
            ),
        }

    @staticmethod
    def _export_choropleths(datacenters, energy_prices, gdp, results):
        datacenter_data = datacenter_choropleth.prepare_datacenter_data(datacenters)
        results.write_plotly_html(
            "datacenter_choropleth",
            datacenter_choropleth.create_datacenter_choropleth(datacenter_data),
        )
        energy_price_data = energy_price_choropleth.prepare_energy_price_data(energy_prices)
        results.write_plotly_html(
            "energy_price_choropleth",
            energy_price_choropleth.create_energy_price_choropleth(energy_price_data),
        )
        gdp_data = gdp_choropleth.prepare_gdp_data(gdp)
        results.write_plotly_html(
            "gdp_choropleth",
            gdp_choropleth.create_gdp_choropleth(gdp_data),
        )

    def run(self) -> None:
        with self.result_writer as results:
            datacenters = parse_datacenter.get_data()
            energy_prices = parse_energy_prices.get_data()
            gdp = parse_gdp.get_data()

            dataset_builder = CountryDatasetBuilder(
                df_datacenters=datacenters,
                df_energy_prices=energy_prices,
                df_gdp=gdp,
            )
            merged_data = dataset_builder.build()
            exclusion_report = dataset_builder.get_exclusion_report()

            results.write_dataframe("datacenters", datacenters)
            results.write_dataframe("energy_prices", energy_prices)
            results.write_dataframe("gdp", gdp)
            results.write_dataframe("merged_data", merged_data)
            results.write_json("merge_report", exclusion_report)

            results.write_json(
                "datacenters_univariate_analysis",
                self._json_safe(univariate_analysis.calculate_column_statistics(
                    merged_data,
                    "datacenters",
                )),
            )
            results.write_json(
                "energy_price_univariate_analysis",
                self._json_safe(univariate_analysis.calculate_column_statistics(
                    merged_data,
                    "energy_price",
                )),
            )
            results.write_json(
                "gdp_univariate_analysis",
                self._json_safe(univariate_analysis.calculate_column_statistics(
                    merged_data,
                    "gdp",
                )),
            )
            evaluation_results = self.run_evaluations(merged_data, results)
            source_comparison_results = self._collect_source_comparisons(results)
            self._export_choropleths(datacenters, energy_prices, gdp, results)
            results.write_json(
                "correlation_regression_results",
                {
                    "merged_data": evaluation_results,
                    "source_comparisons": source_comparison_results,
                },
            )


def main(result_writer: ResultsWriter | None = None, output_root=None) -> None:
    def create_default_result_writer():
        return CompositeResultsWriter((
            FileResultsWriter(output_root=output_root),
            InteractiveResultsWriter(),
        ))

    result_writer: ResultsWriter = (
        result_writer if result_writer is not None else create_default_result_writer()
    )
    MainRunner(result_writer=result_writer).run()


if __name__ == "__main__":
    main()
