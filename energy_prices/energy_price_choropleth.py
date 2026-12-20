import pandas as pd

from energy_prices import parse_energy_prices
from shared_utils.choropleth import create_choropleth, prepare_choropleth_data


def prepare_energy_price_data(data: pd.DataFrame | None = None) -> pd.DataFrame:
    if data is None:
        data = parse_energy_prices.get_data()

    return prepare_choropleth_data(data, value_column="energy_price")


def create_energy_price_choropleth(
    data: pd.DataFrame | None = None,
):
    if data is None:
        data = prepare_energy_price_data()

    return create_choropleth(
        data,
        value_column="energy_price",
        value_label="Energy price (USD/kWh)",
        color_scale="YlOrRd",
        title="Electricity price by country (USD/kWh, 2021)",
        hover_data={"iso3": False, "energy_price": ":.3f"},
    )


def main():
    create_energy_price_choropleth().show()


if __name__ == "__main__":
    main()
