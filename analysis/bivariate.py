from dataclasses import asdict, dataclass
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats

from analysis.analysis_base import Analysis, ResultState
from shared_utils.results import ResultsWriter, json_safe

RegressionMethod = Literal["least_squares", "theil_sen"]
AxisScale = Literal["linear", "log"]


@dataclass(frozen=True)
class AxisSpec:
    column: str
    scale: AxisScale = "linear"
    regression_scale: AxisScale | None = None

    def __post_init__(self):
        if self.scale not in ("linear", "log"):
            raise ValueError(
                f"Unsupported axis scale: {self.scale!r}. Expected 'linear' or 'log'.",
            )
        if self.regression_scale is None:
            object.__setattr__(self, "regression_scale", self.scale)
        elif self.regression_scale not in ("linear", "log"):
            raise ValueError(
                "Unsupported regression scale: "
                f"{self.regression_scale!r}. Expected 'linear' or 'log'.",
            )


@dataclass(frozen=True)
class RegressionFit:
    slope: float
    intercept: float
    estimator: RegressionMethod


@dataclass(frozen=True)
class CorrelationResults:
    sample_size: int
    pearson: float | None
    pearson_p_value: float | None
    spearman: float | None
    spearman_p_value: float | None
    axis_regression: RegressionFit | None

    @property
    def regression(self) -> tuple[float, float] | None:
        fit = self.axis_regression
        return None if fit is None else (fit.slope, fit.intercept)

    @property
    def regression_method(self) -> RegressionMethod | None:
        fit = self.axis_regression
        return None if fit is None else fit.estimator


@dataclass
class _CorrelationResultsState:
    sample_size: int
    pearson: float | None = None
    pearson_p_value: float | None = None
    spearman: float | None = None
    spearman_p_value: float | None = None
    axis_regression: RegressionFit | None = None

    def to_unmodifiable(self) -> CorrelationResults:
        return CorrelationResults(
            sample_size=self.sample_size,
            pearson=self.pearson,
            pearson_p_value=self.pearson_p_value,
            spearman=self.spearman,
            spearman_p_value=self.spearman_p_value,
            axis_regression=self.axis_regression,
        )


class BivariateAnalysis(Analysis[CorrelationResults]):
    def __init__(
        self,
        df,
        x_col: str | AxisSpec,
        y_col: str | AxisSpec,
        *,
        analysis_name: str | None = None,
        source_comparison_dataframe=None,
    ):
        self.df = df
        self.x_axis = self._normalize_axis(x_col)
        self.y_axis = self._normalize_axis(y_col)
        self.x_col = self.x_axis.column
        self.y_col = self.y_axis.column
        self.analysis_name = analysis_name or f"{self.x_col}_vs_{self.y_col}"
        self.source_comparison_dataframe = source_comparison_dataframe
        self.pairwise_data = df[[self.x_col, self.y_col]].dropna()
        if len(self.pairwise_data) < 2:
            raise ValueError(
                f"At least two complete rows are required for {self.x_col} and {self.y_col}",
            )

        self.x_values = self.pairwise_data[self.x_col].to_numpy(dtype=float)
        self.y_values = self.pairwise_data[self.y_col].to_numpy(dtype=float)

        self._results = _CorrelationResultsState(len(self.pairwise_data))

    @staticmethod
    def _normalize_axis(axis: str | AxisSpec) -> AxisSpec:
        if isinstance(axis, AxisSpec):
            return axis
        if isinstance(axis, str):
            return AxisSpec(axis)
        raise TypeError("Each axis must be a column name or an AxisSpec")

    def _get_result_state(self) -> ResultState[CorrelationResults]:
        return self._results

    def calculate_correlations(self) -> CorrelationResults:
        pearson, pearson_p_value = scipy.stats.pearsonr(
            self.x_values,
            self.y_values,
        )
        spearman, spearman_p_value = scipy.stats.spearmanr(
            self.x_values,
            self.y_values,
        )
        self._results.pearson = pearson
        self._results.pearson_p_value = pearson_p_value
        self._results.spearman = spearman
        self._results.spearman_p_value = spearman_p_value
        return self.results

    @staticmethod
    def _validate_regression_method(regression_method: str) -> RegressionMethod:
        if regression_method not in ("least_squares", "theil_sen"):
            raise ValueError(
                "Unsupported regression method: "
                f"{regression_method!r}. Expected 'least_squares' or 'theil_sen'.",
            )
        return regression_method

    def _regression_values(self, axis: AxisSpec, values):
        if axis.regression_scale == "log":
            if np.any(values <= 0):
                raise ValueError(
                    "All values for regression-log-scaled column "
                    f"{axis.column!r} must be positive",
                )
            return np.log(values)
        return values

    @staticmethod
    def _fit_regression(x_values, y_values, estimator: RegressionMethod) -> RegressionFit:
        if estimator == "least_squares":
            regression = scipy.stats.linregress(x_values, y_values)
        else:
            regression = scipy.stats.theilslopes(
                y_values,
                x_values,
                method="joint",
            )
        return RegressionFit(regression.slope, regression.intercept, estimator)

    def calculate_regression_line(
        self,
        regression_method: RegressionMethod | None = None,
    ) -> CorrelationResults:
        if regression_method is None:
            regression_method = "least_squares"
        regression_method = self._validate_regression_method(regression_method)
        if len(set(self.x_values)) < 2:
            raise ValueError(
                "At least two distinct x values are required for regression",
            )

        print(f"Using {regression_method.replace('_', ' ').title()} regression")
        self._results.axis_regression = None
        x_values = self._regression_values(self.x_axis, self.x_values)
        y_values = self._regression_values(self.y_axis, self.y_values)
        self._results.axis_regression = self._fit_regression(
            x_values,
            y_values,
            regression_method,
        )
        return self.results

    def calculate(
        self,
        show_regression_line=True,
        regression_method: RegressionMethod | None = None,
    ) -> CorrelationResults:
        if regression_method is None:
            regression_method = "least_squares"
        regression_method = self._validate_regression_method(regression_method)
        self._results = _CorrelationResultsState(len(self.pairwise_data))
        if show_regression_line:
            self.calculate_regression_line(regression_method)
        self.calculate_correlations()
        return self.results

    def _require_results(self):
        if self._results.pearson is None or self._results.spearman is None:
            raise ValueError("calculate() must be called before plotting or reporting")
        return self.results

    def _artifact_name(self) -> str:
        artifact_type = (
            "source_comparison"
            if self.source_comparison_dataframe is not None
            else "bivariate_analysis"
        )
        return f"{self.analysis_name}.{artifact_type}"

    def _line_x_values(self):
        if self.x_axis.scale == "log":
            return np.geomspace(self.x_values.min(), self.x_values.max(), 100)
        return np.linspace(self.x_values.min(), self.x_values.max(), 100)

    def _axis_regression_coordinates(self):
        x_coordinate = (
            f"ln({self.x_col})"
            if self.x_axis.regression_scale == "log"
            else self.x_col
        )
        y_coordinate = (
            f"ln({self.y_col})"
            if self.y_axis.regression_scale == "log"
            else self.y_col
        )
        return f"{x_coordinate}, {y_coordinate}"

    def plot(self, writer: ResultsWriter | None = None):
        results = self._require_results()
        for axis, values in (
            (self.x_axis, self.x_values),
            (self.y_axis, self.y_values),
        ):
            if axis.scale == "log" and np.any(values <= 0):
                raise ValueError(
                    f"All values for log-scaled column {axis.column!r} must be positive",
                )

        figure = plt.figure(figsize=(8, 6))
        try:
            plt.scatter(self.x_values, self.y_values)
            line_x = self._line_x_values()
            if results.axis_regression is not None:
                fit = results.axis_regression
                model_x = np.log(line_x) if self.x_axis.regression_scale == "log" else line_x
                model_y = fit.slope * model_x + fit.intercept
                line_y = np.exp(model_y) if self.y_axis.regression_scale == "log" else model_y
                plt.plot(
                    line_x,
                    line_y,
                    label=f"Axis-coordinate regression ({self._axis_regression_coordinates()})",
                )
            if results.axis_regression is not None:
                plt.legend()
            plt.xscale(self.x_axis.scale)
            plt.yscale(self.y_axis.scale)
            plt.xlabel(self.x_col)
            plt.ylabel(self.y_col)
            plt.title(
                f"{self.x_col} vs {self.y_col}\n"
                f"Spearman r={results.spearman:.3f}, n={results.sample_size}",
            )
            plt.grid(True)
            if writer is not None:
                writer.write_matplotlib_png(self._artifact_name(), figure)
        finally:
            if writer is not None:
                plt.close(figure)

    def report(self, writer: ResultsWriter | None = None):
        results = self._require_results()
        if writer is not None:
            result_data = asdict(results)
            artifact_name = self._artifact_name()
            if self.source_comparison_dataframe is not None:
                writer.write_dataframe(artifact_name, self.source_comparison_dataframe)
                result_data = {
                    "x_column": self.x_col,
                    "y_column": self.y_col,
                    **result_data,
                }
            writer.write_json(artifact_name, json_safe(result_data))
            return

        print(f"{self.x_col} vs {self.y_col}")
        print(f"N           = {results.sample_size}")
        print(f"Pearson     = {results.pearson:.8f}")
        print(f"Spearman    = {results.spearman:.8f}")
        if results.regression_method == "theil_sen":
            print(f"Regression method = {results.regression_method}")
        fit = results.axis_regression
        if fit is not None:
            print(
                "Axis-coordinate regression "
                f"({self._axis_regression_coordinates()}; estimator={fit.estimator})",
            )
            print(f"Regression slope     = {fit.slope:.8f}")
            print(f"Regression intercept = {fit.intercept:.8f}")

    def show(self):
        plt.show()


def bivariate_analysis(
    df,
    x_col: str | AxisSpec,
    y_col: str | AxisSpec,
    show_regression_line=True,
    regression_method: RegressionMethod | None = None,
):
    return BivariateAnalysis(df, x_col, y_col).run(
        show_regression_line,
        regression_method=regression_method,
    )
