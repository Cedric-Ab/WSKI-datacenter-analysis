import warnings

import pandas as pd

from datacenters import parse_datacenter
from energy_prices import parse_energy_prices
from gdp import parse_gdp
from shared_utils.country_codes import normalize_country_name
from shared_utils.df_utils import check_country_names, merge_outer

COUNTRY_CODE_COLUMN = "country_code"
COUNTRY_INCLUSION_REQUIRED_DATA_COLUMNS = ("energy_price", "gdp")


def _fetch_all_data():
    df_datacenters = parse_datacenter.get_data()
    df_energy_prices = parse_energy_prices.get_data()
    df_gdp = parse_gdp.get_data()

    return df_datacenters, df_energy_prices, df_gdp


def _validate_country_codes(data_frames):
    source_names = ("datacenters", "energy prices", "GDP")
    for source_name, df in zip(source_names, data_frames):
        if COUNTRY_CODE_COLUMN not in df.columns:
            raise ValueError(
                f"{source_name} data is missing the required {COUNTRY_CODE_COLUMN} "
                f"column",
            )

        country_codes = df[COUNTRY_CODE_COLUMN]
        missing_codes = country_codes.isna() | country_codes.astype(
            "string",
        ).str.strip().eq("").fillna(False)
        if missing_codes.any():
            raise ValueError(
                f"{source_name} data contains rows with missing {COUNTRY_CODE_COLUMN}",
            )

        duplicate_codes = country_codes.duplicated(keep=False)
        if duplicate_codes.any():
            duplicates = country_codes[duplicate_codes].unique().tolist()
            raise ValueError(
                f"{source_name} data contains duplicate {COUNTRY_CODE_COLUMN} values: "
                f"{duplicates}",
            )


def _validate_country_names(data_frames):
    source_names = ("datacenters", "energy prices", "GDP")
    for source_name, df in zip(source_names, data_frames):
        if "country" not in df.columns:
            raise ValueError(
                f"{source_name} data is missing the required country column",
            )

        invalid_names = [
            country for country in df["country"]
            if not isinstance(country, str)
               or not country.strip()
               or normalize_country_name(country) != country
        ]
        if invalid_names:
            raise ValueError(
                f"{source_name} data contains missing or unnormalized country names: "
                f"{invalid_names}",
            )


class AllDataMerger:
    """Validate and merge the country data from each source."""

    def __init__(
        self,
        df_datacenters: pd.DataFrame | None = None,
        df_energy_prices: pd.DataFrame | None = None,
        df_gdp: pd.DataFrame | None = None,
    ):
        if df_datacenters is None or df_energy_prices is None or df_gdp is None:
            fetched_data = _fetch_all_data()
        else:
            fetched_data = (None, None, None)

        self.data_frames = (
            df_datacenters if df_datacenters is not None else fetched_data[0],
            df_energy_prices if df_energy_prices is not None else fetched_data[1],
            df_gdp if df_gdp is not None else fetched_data[2],
        )

    def merge(self) -> pd.DataFrame:
        """Return merged countries with normalized names and required data."""
        df_merged = self._merge_all_data()

        missing_required_data = (
            df_merged[list(COUNTRY_INCLUSION_REQUIRED_DATA_COLUMNS)].isna()
        )
        incomplete_rows = missing_required_data.any(axis=1)
        if incomplete_rows.any():
            missing_counts = missing_required_data.sum()
            missing_summary = ", ".join(
                f"{column}: {int(missing_counts[column])}" for column in
                    COUNTRY_INCLUSION_REQUIRED_DATA_COLUMNS
            )
            warnings.warn(
                f"Excluded {int(incomplete_rows.sum())} countries missing analysis "
                f"data "
                f"({missing_summary}); datacenter counts remain missing when no "
                f"source record exists.",
                UserWarning,
                stacklevel=2,
            )

        return df_merged.loc[~incomplete_rows].copy()

    def get_excluded_countries(self) -> dict[str, list[str]]:
        """Return countries excluded from analysis, grouped by missing data column."""
        df_merged = self._merge_all_data()
        missing_required_data = (
            df_merged[list(COUNTRY_INCLUSION_REQUIRED_DATA_COLUMNS)].isna()
        )

        return {
            column: df_merged.loc[missing_required_data[column], "country"].tolist()
            for column in COUNTRY_INCLUSION_REQUIRED_DATA_COLUMNS
        }

    def get_excluded_countries_with_datacenters(self) -> list[str]:
        """Return excluded countries with at least one recorded datacenter."""
        df_merged = self._merge_all_data()
        missing_required_data = (
            df_merged[list(COUNTRY_INCLUSION_REQUIRED_DATA_COLUMNS)].isna()
        )
        excluded = missing_required_data.any(axis=1)
        has_datacenters = df_merged["datacenters"].gt(0)

        return df_merged.loc[excluded & has_datacenters, "country"].tolist()

    def get_merge_report(self) -> dict:
        """Return the exclusion audit for the merged country data."""
        excluded_by_field = self.get_excluded_countries()
        countries_missing_fields = {}
        missing_required_fields = {}
        for field in COUNTRY_INCLUSION_REQUIRED_DATA_COLUMNS:
            countries = excluded_by_field[field]
            missing_required_fields[field] = {
                "count": len(countries),
                "countries": countries,
            }
            for country in countries:
                countries_missing_fields.setdefault(country, []).append(field)

        excluded_with_datacenters = self.get_excluded_countries_with_datacenters()
        excluded_with_datacenters_set = set(excluded_with_datacenters)

        return {
            "required_fields": list(COUNTRY_INCLUSION_REQUIRED_DATA_COLUMNS),
            "missing_required_fields": missing_required_fields,
            "excluded_country_count": len(countries_missing_fields),
            "excluded_countries": [
                {
                    "country": country,
                    "missing_fields": missing_fields,
                    "has_datacenters": country in excluded_with_datacenters_set,
                }
                for country, missing_fields in countries_missing_fields.items()
            ],
            "excluded_countries_with_datacenters": {
                "count": len(excluded_with_datacenters),
                "countries": excluded_with_datacenters,
            },
        }

    def _merge_all_data(self) -> pd.DataFrame:
        all_data = self.data_frames

        _validate_country_names(all_data)
        _validate_country_codes(all_data)
        check_country_names(all_data)

        df_merged = merge_outer(all_data, on=COUNTRY_CODE_COLUMN)

        if df_merged[COUNTRY_CODE_COLUMN].nunique() != len(df_merged):
            raise ValueError("Country codes are not unique after merging data sets!")

        country_columns = [
            column for column in df_merged.columns
            if column.startswith("country_") and column != COUNTRY_CODE_COLUMN
        ]
        df_merged["country"] = df_merged[country_columns].bfill(axis=1).iloc[:, 0]
        df_merged = df_merged.drop(columns=country_columns)
        df_merged["datacenters"] = df_merged["datacenters"].astype("Int64")
        return df_merged


def get_all_data():
    """Return merged data using the default source parsers."""
    return AllDataMerger().merge()


def _print_excluded_countries(dm: AllDataMerger):
    excluded_countries = dm.get_excluded_countries()
    for column, countries in excluded_countries.items():
        if countries:
            print(
                f"Excluded {len(countries)} countries missing {column}: "
                f"{', '.join(countries)}",
            )


if __name__ == "__main__":
    data_merger = AllDataMerger()
    print(data_merger.merge().sort_values("datacenters", ascending=False).to_string())
    _print_excluded_countries(data_merger)
    print(
        "Excluded countries with datacenters: "
        f"{', '.join(data_merger.get_excluded_countries_with_datacenters())}",
    )
