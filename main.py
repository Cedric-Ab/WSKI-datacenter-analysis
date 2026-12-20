"""Run the analysis and write its results bundle.

By default, CSV tables (the cleaned source data, merged data, and source
comparisons), merge reports, and standalone choropleth HTML files are written
directly to ``_results/``. Analysis methods combine dotted group prefixes with
artifact names before the writer adds each format extension. Pass ``output_root``
to ``main()`` to choose another location.
The latest bundle stays at that root, while a later successful run archives
the previous bundle and its manifest under ``<output_root>/<run_id>/``.
"""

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
from shared_utils.results import (
    CompositeResultsWriter,
    FileResultsWriter,
    InteractiveResultsWriter,
    ResultsWriter,
)


class MainRunner:
    def __init__(self, result_writer: ResultsWriter):
        self.result_writer: ResultsWriter = result_writer

    @classmethod
    def run_evaluations(cls, dataframe, results):
        bivariate.BivariateAnalysis(
            dataframe,
            bivariate.AxisSpec("datacenters", scale="log", regression_scale="log"),
            bivariate.AxisSpec("energy_price"),
            analysis_name="datacenters_vs_energy_price",
        ).run(writer=results, regression_method="theil_sen")
        bivariate.BivariateAnalysis(
            dataframe,
            bivariate.AxisSpec("datacenters", scale="log", regression_scale="log"),
            bivariate.AxisSpec("gdp", scale="log", regression_scale="log"),
            analysis_name="datacenters_vs_gdp",
        ).run(writer=results, regression_method="theil_sen")

    @classmethod
    def _run_source_comparison(cls, dataframe, x_column, y_column, name, results):
        bivariate.BivariateAnalysis(
            dataframe,
            x_column,
            y_column,
            analysis_name=name,
            source_comparison_dataframe=dataframe,
        ).run(writer=results)

    @classmethod
    def _collect_source_comparisons(cls, results):
        energy_price_data = parse_energy_prices.merged_data_sets()
        gdp_data = parse_gdp.merged_data_sets()
        cls._run_source_comparison(
            energy_price_data,
            "energy_price_bb",
            "energy_price_statista",
            "energy_price",
            results,
        )
        cls._run_source_comparison(
            gdp_data,
            "gdp_kaggle",
            "gdp_worldbank",
            "gdp",
            results,
        )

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

            univariate_analysis.UnivariateAnalysis(merged_data, "datacenters").run(writer=results)
            univariate_analysis.UnivariateAnalysis(merged_data, "energy_price").run(writer=results)
            univariate_analysis.UnivariateAnalysis(merged_data, "gdp").run(writer=results)
            self.run_evaluations(merged_data, results)
            self._collect_source_comparisons(results)
            self._export_choropleths(datacenters, energy_prices, gdp, results)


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
