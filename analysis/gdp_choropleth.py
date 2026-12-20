import pandas as pd

from parsing import parse_gdp
from shared_utils.choropleth import create_choropleth, prepare_choropleth_data


def prepare_gdp_data(data: pd.DataFrame | None = None) -> pd.DataFrame:
    if data is None:
        data = parse_gdp.get_data()

    return prepare_choropleth_data(data, value_column="gdp")


def create_gdp_choropleth(
    data: pd.DataFrame | None = None,
):
    if data is None:
        data = prepare_gdp_data()

    return create_choropleth(
        data,
        value_column="gdp",
        value_label="GDP",
        color_scale="YlOrRd",
        title="GDP by country",
    )


def main():
    create_gdp_choropleth().show()


if __name__ == "__main__":
    main()