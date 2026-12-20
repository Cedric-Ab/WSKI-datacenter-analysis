from . import bivariate, multivariate
from .all_data import get_all_data


def do_evaluation():
    df = get_all_data()

    bivariate.bivariate_analysis(
        df,
        bivariate.AxisSpec("datacenters", scale="log", regression_scale="log"),
        bivariate.AxisSpec("energy_price"),
        regression_method="theil_sen",
    )
    bivariate.bivariate_analysis(
        df,
        # bivariate.AxisSpec("datacenters"),
        bivariate.AxisSpec("datacenters", scale="log", regression_scale="log"),
        # bivariate.AxisSpec("gdp"),
        bivariate.AxisSpec("gdp", scale="log", regression_scale="log"),
        regression_method="theil_sen",
    )
    # bivariate.bivariate_analysis(
    #     df,
    #     bivariate.AxisSpec("gdp", scale="log", regression_scale="log"),
    #     bivariate.AxisSpec("energy_price", regression_scale="log"),
    #     regression_method="theil_sen",
    # )

    # multivariate.pairplot(
    #     df,
    #     [
    #         "datacenters",
    #         "gdp",
    #         "energy_price",
    #     ],
    # )


if __name__ == "__main__":
    do_evaluation()
