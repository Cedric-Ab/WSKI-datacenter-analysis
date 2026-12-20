import numpy as np
import pandas as pd

from shared_utils.country_codes import country_to_iso3


def prepare_choropleth_data(
    data: pd.DataFrame,
    value_column: str,
    country_column: str = "country",
    log_scale: bool = False,
) -> pd.DataFrame:
    required_columns = {country_column, value_column}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(
            f"Choropleth data is missing required columns: {sorted(missing_columns)}",
        )

    plot_data = data.dropna(subset=[country_column, value_column]).copy()
    plot_data[country_column] = plot_data[country_column].astype("string").str.strip()
    plot_data = plot_data.loc[plot_data[country_column].ne("")].copy()
    if log_scale:
        values = pd.to_numeric(plot_data[value_column], errors="coerce")
        if values.isna().any():
            raise ValueError("Log-scaled choropleth values must be numeric")
        if values.lt(0).any():
            raise ValueError("Log-scaled choropleth values must be non-negative")
        plot_data[f"{value_column}_actual"] = values
        plot_data[value_column] = np.log1p(values)

    plot_data["iso3"] = plot_data[country_column].apply(country_to_iso3)
    plot_data = plot_data.dropna(subset=["iso3"])

    if plot_data.empty:
        raise ValueError(
            "No countries with valid choropleth values and ISO-3 codes were found",
        )

    return plot_data


def create_choropleth(
    data: pd.DataFrame,
    value_column: str,
    country_column: str = "country",
    title: str | None = None,
    value_label: str | None = None,
    color_scale: str = "YlOrRd",
    hover_data: dict | None = None,
    hover_labels: dict | None = None,
):
    import plotly.express as px

    required_columns = {country_column, value_column, "iso3"}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(
            "Prepared choropleth data is missing required columns: "
            f"{sorted(missing_columns)}",
        )
    if data.empty:
        raise ValueError("Prepared choropleth data must not be empty")
    plot_data = data.copy()

    display_label = value_label or value_column.replace("_", " ").title()
    labels = {value_column: display_label, **(hover_labels or {})}
    return px.choropleth(
        plot_data,
        locations="iso3",
        locationmode="ISO-3",
        color=value_column,
        hover_name=country_column,
        labels=labels,
        color_continuous_scale=color_scale,
        projection="natural earth",
        title=title or f"{display_label} by country",
        hover_data=hover_data or {"iso3": False},
    )