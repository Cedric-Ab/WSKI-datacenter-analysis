import math

import numpy as np
import pandas as pd
from plotly.graph_objects import Figure

from analysis.analysis_base import Analysis
from shared_utils.country_codes import country_to_iso3
from shared_utils.constants import (
    COUNTRY_COLUMN,
    DATACENTERS_COLUMN,
    ENERGY_PRICE_COLUMN,
    GDP_COLUMN,
)
from shared_utils.results import ResultsWriter

ISO3_COLUMN = "iso3"


class ChoroplethAnalysis(Analysis[None]):
    @staticmethod
    def datacenter_parameters() -> dict[str, object]:
        return {
            "value_column": DATACENTERS_COLUMN,
            "log_scale": True,
            "title": "Number of datacenters by country",
            "labels": {DATACENTERS_COLUMN: "Number of datacenters"},
            "color_scale": "YlOrRd",
            "value_format": ",.0f",
        }

    @staticmethod
    def energy_price_parameters() -> dict[str, object]:
        return {
            "value_column": ENERGY_PRICE_COLUMN,
            "title": "Electricity price by country (USD/kWh, 2021)",
            "labels": {ENERGY_PRICE_COLUMN: "Energy price (USD/kWh)"},
            "color_scale": "YlOrRd",
            "value_format": ".3~f",
        }

    @staticmethod
    def gdp_parameters() -> dict[str, object]:
        return {
            "value_column": GDP_COLUMN,
            "log_scale": True,
            "title": "GDP by country (USD billions)",
            "labels": {GDP_COLUMN: "GDP (USD billions)"},
            "color_scale": "YlOrRd",
            "value_format": ",.3~f",
            "display_divisor": 1_000_000_000,
        }

    @staticmethod
    def _log_colorbar_ticks(
        values: pd.Series,
        value_format: str | None = None,
        display_divisor: float = 1.0,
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
                formatted_value = format(value / display_divisor, format_spec)
                if trim_zeros:
                    mantissa, separator, exponent = formatted_value.partition("e")
                    if not separator:
                        mantissa, separator, exponent = formatted_value.partition("E")
                    if "." in mantissa:
                        mantissa = mantissa.rstrip("0").rstrip(".")
                    formatted_value = mantissa + separator + exponent
                tick_text.append(formatted_value)
        return np.log1p(raw_ticks).tolist(), tick_text

    def __init__(
        self,
        data: pd.DataFrame,
        value_column: str,
        *,
        log_scale: bool = False,
        title: str | None = None,
        labels: dict[str, str] | None = None,
        color_scale: str = "YlOrRd",
        value_format: str | None = None,
        display_divisor: float = 1.0,
        analysis_name: str | None = None,
    ):
        if not math.isfinite(display_divisor) or display_divisor <= 0:
            raise ValueError("display_divisor must be a positive finite number")
        self.data = data.copy()
        self.value_column = value_column
        self.log_scale = log_scale
        self.title = title
        self.labels = labels
        self.color_scale = color_scale
        self.value_format = value_format
        self.display_divisor = display_divisor
        self.analysis_name = analysis_name or value_column
        self._data_prepared = False
        self._figure: Figure | None = None

    def _get_result_state(self) -> None:
        return None

    def _prepare_choropleth_data(self) -> None:
        required_columns = {COUNTRY_COLUMN, self.value_column}
        missing_columns = required_columns - set(self.data.columns)
        if missing_columns:
            raise ValueError(
                f"Choropleth data is missing required columns: {sorted(missing_columns)}",
            )

        if self._data_prepared:
            return

        self.data = (
            self.data[[COUNTRY_COLUMN, self.value_column]].dropna(
                subset=[COUNTRY_COLUMN, self.value_column],
            ).copy()
        )
        self.data[COUNTRY_COLUMN] = self.data[COUNTRY_COLUMN].astype("string").str.strip()
        self.data = self.data.loc[self.data[COUNTRY_COLUMN].ne("")].copy()
        if self.log_scale:
            values = pd.to_numeric(self.data[self.value_column], errors="coerce")
            if values.isna().any():
                raise ValueError("Log-scaled choropleth values must be numeric")
            if values.lt(0).any():
                raise ValueError("Log-scaled choropleth values must be non-negative")
            self.data[f"{self.value_column}_actual"] = values
            self.data[self.value_column] = np.log1p(values)

        self.data[ISO3_COLUMN] = self.data[COUNTRY_COLUMN].apply(country_to_iso3)
        self.data = self.data.dropna(subset=[ISO3_COLUMN])

        if self.data.empty:
            raise ValueError(
                "No countries with valid choropleth values and ISO-3 codes were found",
            )

        self._data_prepared = True

    def calculate(self) -> None:
        self._prepare_choropleth_data()

    def _create_choropleth_figure(self) -> Figure:
        if not self._data_prepared:
            raise ValueError("calculate() must be called before creating choropleth figure")

        import plotly.express as px

        display_label = (self.labels or {}).get(self.value_column) or self.value_column.replace("_", " ").title()
        plot_labels = {**(self.labels or {}), self.value_column: display_label}
        displayed_value_column = f"{self.value_column}_actual" if self.log_scale else self.value_column
        plot_data = self.data.copy()
        plot_data["_display_value"] = plot_data[displayed_value_column] / self.display_divisor
        if not self.log_scale:
            plot_data[self.value_column] = plot_data[self.value_column] / self.display_divisor
        hover_value = "%{customdata[1]}"
        if self.value_format is not None:
            hover_value = f"%{{customdata[1]:{self.value_format}}}"

        figure = px.choropleth(
            plot_data,
            locations=ISO3_COLUMN,
            locationmode="ISO-3",
            color=self.value_column,
            custom_data=[COUNTRY_COLUMN, "_display_value"],
            labels=plot_labels,
            color_continuous_scale=self.color_scale,
            projection="natural earth",
            title=self.title or f"{display_label} by country",
        )
        figure.update_traces(
            hovertemplate=f"<b>%{{customdata[0]}}</b><br>{display_label}: {hover_value}<extra></extra>",
        )
        if self.log_scale:
            tick_values, tick_text = self._log_colorbar_ticks(
                self.data[f"{self.value_column}_actual"],
                self.value_format,
                self.display_divisor,
            )
            figure.update_coloraxes(
                colorbar={
                    "tickmode": "array",
                    "tickvals": tick_values,
                    "ticktext": tick_text,
                },
            )
        elif self.value_format is not None:
            figure.update_coloraxes(colorbar={"tickformat": self.value_format})
        figure.update_coloraxes(colorbar={"title": {"text": ""}})
        return figure

    def plot(self, writer: ResultsWriter | None = None) -> None:
        self._figure = self._create_choropleth_figure()
        if writer is not None and self._figure is not None:
            writer.write_plotly_html(f"{self.analysis_name}.choropleth", self._figure)

    def show(self) -> None:
        if self._figure is None:
            raise ValueError("plot() must be called before showing choropleth figure")
        self._figure.show()
