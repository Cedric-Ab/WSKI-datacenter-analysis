from dataclasses import asdict, dataclass

import pandas as pd

from data_analysis.analysis_base import Analysis, ResultState


@dataclass(frozen=True)
class DescriptiveStatisticsResults:
    mean: float | None = None
    median: float | None = None
    mean_absolute_deviation: float | None = None
    median_absolute_deviation: float | None = None
    variance: float | None = None
    standard_deviation: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    range: float | None = None
    first_quartile: float | None = None
    third_quartile: float | None = None
    interquartile_range: float | None = None


@dataclass
class _DescriptiveStatisticsResultsState:
    mean: float | None = None
    median: float | None = None
    mean_absolute_deviation: float | None = None
    median_absolute_deviation: float | None = None
    variance: float | None = None
    standard_deviation: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    range: float | None = None
    first_quartile: float | None = None
    third_quartile: float | None = None
    interquartile_range: float | None = None

    def to_unmodifiable(self) -> DescriptiveStatisticsResults:
        return DescriptiveStatisticsResults(**vars(self))


class DescriptiveStatisticsAnalysis(Analysis[DescriptiveStatisticsResults]):
    def __init__(self, df: pd.DataFrame, column: str):
        self.df = df
        self.column = column
        self._validate_column()
        self._results = _DescriptiveStatisticsResultsState()

    def _get_result_state(self) -> ResultState[DescriptiveStatisticsResults]:
        return self._results

    def _validate_column(self) -> None:
        if self.column not in self.df.columns:
            raise ValueError(f"Columns not found: {[self.column]}")
        if not pd.api.types.is_numeric_dtype(self.df[self.column]):
            raise ValueError(f"Columns must be numeric: {[self.column]}")

    def calculate(self) -> DescriptiveStatisticsResults:
        self._validate_column()
        values = self.df[self.column]
        mean = values.mean()
        median = values.median()
        first_quartile = values.quantile(0.25)
        third_quartile = values.quantile(0.75)

        self._results = _DescriptiveStatisticsResultsState(
            mean=float(mean),
            median=float(median),
            mean_absolute_deviation=float(values.sub(mean).abs().mean()),
            median_absolute_deviation=float(values.sub(median).abs().median()),
            variance=float(values.var()),
            standard_deviation=float(values.std()),
            minimum=float(values.min()),
            maximum=float(values.max()),
            range=float(values.max() - values.min()),
            first_quartile=float(first_quartile),
            third_quartile=float(third_quartile),
            interquartile_range=float(third_quartile - first_quartile),
        )
        return self.results

    def report(self) -> None:
        results = self.results
        if results.mean is None:
            raise ValueError("calculate() must be called before reporting")

        print(f"Descriptive statistics for {self.column}")
        for name, value in asdict(results).items():
            print(f"{name} = {value:.8f}")


def calculate_column_statistics(df: pd.DataFrame, column: str) -> dict[str, float]:
    """Calculate descriptive and dispersion statistics for one numeric column."""
    results = DescriptiveStatisticsAnalysis(df, column).calculate()
    return asdict(results)


def calculate_statistics(df: pd.DataFrame, columns: list[str] | None = None) -> dict[str, dict[str, float]]:
    """Calculate descriptive and dispersion statistics for numeric columns.

    Missing values are ignored. Variance and standard deviation use the sample
    convention (ddof=1); median absolute deviation is unscaled.
    """
    if columns is None:
        data = df.select_dtypes(include="number")
    else:
        missing_columns = [column for column in columns if column not in df.columns]
        if missing_columns:
            raise ValueError(f"Columns not found: {missing_columns}")

        non_numeric_columns = [
            column for column in columns
            if not pd.api.types.is_numeric_dtype(df[column])
        ]
        if non_numeric_columns:
            raise ValueError(f"Columns must be numeric: {non_numeric_columns}")

        data = df[columns]

    if data.shape[1] == 0:
        raise ValueError("At least one numeric column is required")

    return {
        column: calculate_column_statistics(data, column)
        for column in data.columns
    }