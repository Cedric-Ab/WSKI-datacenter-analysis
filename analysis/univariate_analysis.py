from dataclasses import asdict, dataclass

import pandas as pd

from analysis.analysis_base import Analysis, ResultState
from shared_utils.results import ResultsWriter, json_safe


@dataclass(frozen=True)
class UnivariateAnalysisResults:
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
class _UnivariateAnalysisResultsState:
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

    def to_unmodifiable(self) -> UnivariateAnalysisResults:
        return UnivariateAnalysisResults(**vars(self))


class UnivariateAnalysis(Analysis[UnivariateAnalysisResults]):
    def __init__(self, df: pd.DataFrame, column: str, name: str | None = None):
        self.df = df
        self.column = column
        self.name = column if name is None else name
        self._validate_column()
        self._results = _UnivariateAnalysisResultsState()

    def _get_result_state(self) -> ResultState[UnivariateAnalysisResults]:
        return self._results

    def _validate_column(self) -> None:
        if self.column not in self.df.columns:
            raise ValueError(f"Columns not found: {[self.column]}")
        if not pd.api.types.is_numeric_dtype(self.df[self.column]):
            raise ValueError(f"Columns must be numeric: {[self.column]}")

    def calculate(self) -> UnivariateAnalysisResults:
        self._validate_column()
        values = self.df[self.column]
        mean = values.mean()
        median = values.median()
        first_quartile = values.quantile(0.25)
        third_quartile = values.quantile(0.75)

        self._results = _UnivariateAnalysisResultsState(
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

    def report(self, writer: ResultsWriter | None = None) -> None:
        results = self.results
        if results.mean is None:
            raise ValueError("calculate() must be called before reporting")

        if writer is not None:
            writer.write_json(
                f"{self.name}.univariate_analysis",
                json_safe(asdict(results)),
            )
            return

        print(f"Univariate analysis for {self.name}")
        for name, value in asdict(results).items():
            print(f"{name} = {value:.8f}")


def calculate_column_statistics(df: pd.DataFrame, column: str) -> dict[str, float]:
    """Calculate univariate statistics for one numeric column."""
    results = UnivariateAnalysis(df, column).calculate()
    return asdict(results)