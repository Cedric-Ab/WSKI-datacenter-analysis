import math

import numpy as np
import pandas as pd
from plotly.graph_objects import Figure

from shared_utils.country_codes import country_to_iso3


def _prepare_choropleth_data(
    data: pd.DataFrame,
    value_column: str,
    log_scale: bool = False,
) -> pd.DataFrame:
    country_column = "country"
    required_columns = {country_column, value_column}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(
            f"Choropleth data is missing required columns: {sorted(missing_columns)}",
        )

    plot_data = data[[country_column, value_column]].dropna(
        subset=[country_column, value_column],
    ).copy()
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


def _log_colorbar_ticks(
    values: pd.Series,
    value_format: str | None = None,
) -> tuple[list[float], list[str]]:
    minimum = float(values.min())
    maximum = float(values.max())
    ticks = {minimum, maximum}
    if minimum == 0:
        ticks.add(0.0)

    if maximum >= 1:
        first_exponent = max(0, math.ceil(math.log10(minimum))) if minimum > 0 else 0
        last_exponent = math.floor(math.log10(maximum))
        exponent_step = max(1, math.ceil((last_exponent - first_exponent) / 4))
        ticks.update(
            float(10 ** exponent)
            for exponent in range(first_exponent, last_exponent + 1, exponent_step)
        )

    raw_ticks = sorted(ticks)
    if len(raw_ticks) > 2:
        minimum_spacing = (math.log1p(maximum) - math.log1p(minimum)) * 0.1
        spaced_ticks = [raw_ticks[0]]
        for value in raw_ticks[1:-1]:
            position = math.log1p(value)
            if (
                position - math.log1p(spaced_ticks[-1]) >= minimum_spacing
                and math.log1p(maximum) - position >= minimum_spacing
            ):
                spaced_ticks.append(value)
        spaced_ticks.append(raw_ticks[-1])
        raw_ticks = spaced_ticks

    if value_format is None:
        tick_text = [
            f"{value:,.0f}" if value.is_integer() else f"{value:,}"
            for value in raw_ticks
        ]
    else:
        trim_zeros = "~" in value_format
        format_spec = value_format.replace("~", "")
        tick_text = []
        for value in raw_ticks:
            formatted_value = format(value, format_spec)
            if trim_zeros:
                mantissa, separator, exponent = formatted_value.partition("e")
                if not separator:
                    mantissa, separator, exponent = formatted_value.partition("E")
                if "." in mantissa:
                    mantissa = mantissa.rstrip("0").rstrip(".")
                formatted_value = mantissa + separator + exponent
            tick_text.append(formatted_value)
    return np.log1p(raw_ticks).tolist(), tick_text


def datacenter_choropleth_parameters() -> dict[str, object]:
    return {
        "value_column": "datacenters",
        "log_scale": True,
        "title": "Number of datacenters by country",
        "labels": {"datacenters": "Number of datacenters"},
        "color_scale": "YlOrRd",
        "value_format": ",.0f",
    }


def energy_price_choropleth_parameters() -> dict[str, object]:
    return {
        "value_column": "energy_price",
        "title": "Electricity price by country (USD/kWh, 2021)",
        "labels": {"energy_price": "Energy price (USD/kWh)"},
        "color_scale": "YlOrRd",
        "value_format": ".3~f",
    }


def gdp_choropleth_parameters() -> dict[str, object]:
    return {
        "value_column": "gdp",
        "log_scale": True,
        "title": "GDP by country",
        "labels": {"gdp": "GDP"},
        "color_scale": "YlOrRd",
    }


def create_choropleth(
    data: pd.DataFrame,
    value_column: str,
    *,
    log_scale: bool = False,
    title: str | None = None,
    labels: dict[str, str] | None = None,
    color_scale: str = "YlOrRd",
    value_format: str | None = None,
) -> Figure:
    import plotly.express as px

    country_column = "country"
    plot_data = _prepare_choropleth_data(data, value_column, log_scale)

    display_label = (labels or {}).get(value_column) or value_column.replace("_", " ").title()
    plot_labels = {**(labels or {}), value_column: display_label}
    displayed_value_column = f"{value_column}_actual" if log_scale else value_column
    hover_value = "%{customdata[1]}"
    if value_format is not None:
        hover_value = f"%{{customdata[1]:{value_format}}}"

    figure = px.choropleth(
        plot_data,
        locations="iso3",
        locationmode="ISO-3",
        color=value_column,
        custom_data=[country_column, displayed_value_column],
        labels=plot_labels,
        color_continuous_scale=color_scale,
        projection="natural earth",
        title=title or f"{display_label} by country",
    )
    figure.update_traces(
        hovertemplate=f"<b>%{{customdata[0]}}</b><br>{display_label}: {hover_value}<extra></extra>",
    )
    if log_scale:
        tick_values, tick_text = _log_colorbar_ticks(
            plot_data[f"{value_column}_actual"],
            value_format,
        )
        figure.update_coloraxes(
            colorbar={
                "tickmode": "array",
                "tickvals": tick_values,
                "ticktext": tick_text,
            },
        )
    elif value_format is not None:
        figure.update_coloraxes(colorbar={"tickformat": value_format})
    figure.update_coloraxes(colorbar={"title": {"text": ""}})
    return figure