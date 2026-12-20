"""Run the analysis and write its results bundle.

By default, CSV tables (the cleaned source data and merged data), merge
reports, and standalone choropleth HTML files are written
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
    NameReportingResultsWriter,
    ResultsWriter,
)


class MainRunner:
    def __init__(self, result_writer: ResultsWriter):
        self.result_writer: ResultsWriter = result_writer

    @staticmethod
    def _export_choropleths(datacenters, energy_prices, gdp, results):
        datacenter_data = datacenter_choropleth.prepare_datacenter_data(datacenters)
        results.write_plotly_html(
            "datacenters.choropleth",
            datacenter_choropleth.create_datacenter_choropleth(datacenter_data),
        )
        energy_price_data = energy_price_choropleth.prepare_energy_price_data(energy_prices)
        results.write_plotly_html(
            "energy_price.choropleth",
            energy_price_choropleth.create_energy_price_choropleth(energy_price_data),
        )
        gdp_data = gdp_choropleth.prepare_gdp_data(gdp)
        results.write_plotly_html(
            "gdp.choropleth",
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

            for (name, data) in [
                ("datacenters.data", datacenters),
                ("energy_price.data", energy_prices),
                ("gdp.data", gdp),
            ]:
                results.write_dataframe(name, data)

            results.write_dataframe("all.data", merged_data)
            results.write_json("all.exclusion_report", exclusion_report)

            for analysis in [
                univariate_analysis.UnivariateAnalysis(merged_data, "datacenters"),
                univariate_analysis.UnivariateAnalysis(merged_data, "energy_price"),
                univariate_analysis.UnivariateAnalysis(merged_data, "gdp"),
            ]:
                analysis.run(writer=results)

            bivariate.BivariateAnalysis(
                merged_data,
                bivariate.AxisSpec("datacenters", scale="log", regression_scale="log"),
                bivariate.AxisSpec("energy_price"),
                analysis_name="datacenters_vs_energy_price",
            ).run(writer=results, regression_method="theil_sen")
            bivariate.BivariateAnalysis(
                merged_data,
                bivariate.AxisSpec("datacenters", scale="log", regression_scale="log"),
                bivariate.AxisSpec("gdp", scale="log", regression_scale="log"),
                analysis_name="datacenters_vs_gdp",
            ).run(writer=results, regression_method="theil_sen")

            self._export_choropleths(datacenters, energy_prices, gdp, results)


def main(result_writer: ResultsWriter | None = None, output_root=None) -> None:
    def create_default_result_writer():
        return CompositeResultsWriter((
            FileResultsWriter(output_root=output_root),
            InteractiveResultsWriter(),
            NameReportingResultsWriter(),
        ))

    result_writer: ResultsWriter = (
        result_writer if result_writer is not None else create_default_result_writer()
    )
    MainRunner(result_writer=result_writer).run()


if __name__ == "__main__":
    main()
