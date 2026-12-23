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
from analysis.choropleth import ChoroplethAnalysis
from analysis.country_dataset import CountryDatasetBuilder
from parsing import parse_datacenter
from parsing import parse_energy_prices
from parsing import parse_gdp
from shared_utils.constants import (
    ALL,
    DATACENTERS_COLUMN,
    ENERGY_PRICE_COLUMN,
    GDP_COLUMN,
)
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
        ChoroplethAnalysis(
            datacenters,
            **ChoroplethAnalysis.datacenter_parameters(),
        ).run(writer=results)
        ChoroplethAnalysis(
            energy_prices,
            **ChoroplethAnalysis.energy_price_parameters(),
        ).run(writer=results)
        ChoroplethAnalysis(
            gdp,
            **ChoroplethAnalysis.gdp_parameters(),
        ).run(writer=results)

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
                (
                    f"{DATACENTERS_COLUMN}.data",
                    datacenters,
                ),
                (
                    f"{ENERGY_PRICE_COLUMN}.data",
                    energy_prices,
                ),
                (
                    f"{GDP_COLUMN}.data",
                    gdp,
                ),
            ]:
                results.write_dataframe(name, data)

            results.write_dataframe(
                f"{ALL}.data",
                merged_data,
            )
            results.write_json(
                f"{ALL}.exclusion_report",
                exclusion_report,
            )

            for analysis in [
                univariate_analysis.UnivariateAnalysis(merged_data, DATACENTERS_COLUMN),
                univariate_analysis.UnivariateAnalysis(merged_data, ENERGY_PRICE_COLUMN),
                univariate_analysis.UnivariateAnalysis(merged_data, GDP_COLUMN),
            ]:
                analysis.run(writer=results)

            bivariate.BivariateAnalysis(
                merged_data,
                bivariate.AxisSpec(DATACENTERS_COLUMN, scale="log", regression_scale="log"),
                bivariate.AxisSpec(ENERGY_PRICE_COLUMN),
            ).run(writer=results, regression_method="theil_sen")
            bivariate.BivariateAnalysis(
                merged_data,
                bivariate.AxisSpec(DATACENTERS_COLUMN, scale="log", regression_scale="log"),
                bivariate.AxisSpec(GDP_COLUMN, scale="log", regression_scale="log"),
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
