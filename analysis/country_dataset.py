import warnings

import pandas as pd

from shared_utils.constants import (
    COUNTRY_CODE_COLUMN,
    COUNTRY_COLUMN,
    COUNTRY_INCLUSION_REQUIRED_DATA_COLUMNS,
    DATACENTERS_COLUMN,
    ENERGY_PRICE_COLUMN,
    GDP_COLUMN,
)
from shared_utils.country_codes import normalize_country_name
from shared_utils.df_utils import check_country_names, merge_outer

SOURCE_NAMES = (DATACENTERS_COLUMN, "energy prices", GDP_COLUMN)


def _validate_country_codes(data_frames):
    for source_name, df in zip(SOURCE_NAMES, data_frames):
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
    for source_name, df in zip(SOURCE_NAMES, data_frames):
        if COUNTRY_COLUMN not in df.columns:
            raise ValueError(
                f"{source_name} data is missing the required {COUNTRY_COLUMN} column",
            )

        invalid_names = [
            country for country in df[COUNTRY_COLUMN]
            if not isinstance(country, str)
               or not country.strip()
               or normalize_country_name(country) != country
        ]
        if invalid_names:
            raise ValueError(
                f"{source_name} data contains missing or unnormalized country names: "
                f"{invalid_names}",
            )


class CountryDatasetBuilder:
    """Validate and merge the country data from each source."""

    def __init__(
        self,
        df_datacenters: pd.DataFrame,
        df_energy_prices: pd.DataFrame,
        df_gdp: pd.DataFrame,
    ):
        self.data_frames = (df_datacenters, df_energy_prices, df_gdp)

    def build(self) -> pd.DataFrame:
        """Return merged countries with normalized names and required data."""
        df_merged = self._merge_source_data()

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

    def get_excluded_countries_by_field(self) -> dict[str, list[str]]:
        """Return countries excluded from analysis, grouped by missing data column."""
        df_merged = self._merge_source_data()
        return self._get_excluded_countries_by_field(df_merged)

    @staticmethod
    def _get_excluded_countries_by_field(df_merged: pd.DataFrame) -> dict[str, list[str]]:
        missing_required_data = (
            df_merged[list(COUNTRY_INCLUSION_REQUIRED_DATA_COLUMNS)].isna()
        )

        return {
            column: df_merged.loc[missing_required_data[column], COUNTRY_COLUMN].tolist()
            for column in COUNTRY_INCLUSION_REQUIRED_DATA_COLUMNS
        }

    def get_excluded_countries_with_datacenters(self) -> list[str]:
        """Return excluded countries with at least one recorded datacenter."""
        df_merged = self._merge_source_data()
        return self._get_excluded_countries_with_datacenters(df_merged)

    @staticmethod
    def _get_excluded_countries_with_datacenters(df_merged: pd.DataFrame) -> list[str]:
        missing_required_data = (
            df_merged[list(COUNTRY_INCLUSION_REQUIRED_DATA_COLUMNS)].isna()
        )
        excluded = missing_required_data.any(axis=1)
        has_datacenters = df_merged[DATACENTERS_COLUMN].gt(0)

        return df_merged.loc[excluded & has_datacenters, COUNTRY_COLUMN].tolist()

    def get_exclusion_report(self) -> dict:
        """Return the exclusion audit for the merged country data."""
        df_merged = self._merge_source_data()
        excluded_by_field = self._get_excluded_countries_by_field(df_merged)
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

        excluded_with_datacenters = self._get_excluded_countries_with_datacenters(
            df_merged,
        )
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

    def _merge_source_data(self) -> pd.DataFrame:
        all_data = self.data_frames

        _validate_country_names(all_data)
        _validate_country_codes(all_data)
        check_country_names(all_data)

        df_merged = merge_outer(all_data, on=COUNTRY_CODE_COLUMN)

        if df_merged[COUNTRY_CODE_COLUMN].nunique() != len(df_merged):
            raise ValueError("Country codes are not unique after merging data sets!")

        country_columns = [
            column for column in df_merged.columns
            if column.startswith(f"{COUNTRY_COLUMN}_") and column != COUNTRY_CODE_COLUMN
        ]
        df_merged[COUNTRY_COLUMN] = df_merged[country_columns].bfill(axis=1).iloc[:, 0]
        df_merged = df_merged.drop(columns=country_columns)
        df_merged[DATACENTERS_COLUMN] = df_merged[DATACENTERS_COLUMN].astype("Int64")
        return df_merged
