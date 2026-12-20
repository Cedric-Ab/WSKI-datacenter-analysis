import pandas as pd

from datacenters import parse_datacenter
from shared_utils.choropleth import create_choropleth, prepare_choropleth_data


def prepare_datacenter_data(data: pd.DataFrame | None = None) -> pd.DataFrame:
    if data is None:
        data = parse_datacenter.get_data()

    return prepare_choropleth_data(data, value_column="datacenters", log_scale=True)


def create_datacenter_choropleth(
    data: pd.DataFrame | None = None,
):
    if data is None:
        data = prepare_datacenter_data()

    return create_choropleth(
        data,
        value_column="datacenters",
        value_label="ln(Number of datacenters + 1)",
        color_scale="YlOrRd",
        title="Number of datacenters by country",
        hover_data={
            "iso3": False,
            "datacenters": False,
            "datacenters_actual": ":,.0f",
        },
        hover_labels={"datacenters_actual": "Number of datacenters"},
    )


def main():
    create_datacenter_choropleth().show()


if __name__ == "__main__":
    main()