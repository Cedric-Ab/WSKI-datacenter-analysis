import matplotlib.pyplot as plt

from analysis.analysis_base import Analysis, ResultState
from shared_utils.results import ResultsWriter


class _MultivariateResultState:
    def to_unmodifiable(self) -> None:
        return None


class MultivariateAnalysis(Analysis[None]):
    def __init__(self, df, cols: list):
        self.df = df
        self.cols = cols
        self._results = _MultivariateResultState()

    def _get_result_state(self) -> ResultState[None]:
        return self._results

    def calculate(self) -> None:
        pass

    def plot(self, writer: ResultsWriter | None = None) -> None:
        import seaborn as sns

        pairplot = sns.pairplot(self.df[self.cols])
        if writer is not None:
            try:
                writer.write_matplotlib_png("multivariate_analysis", pairplot.fig)
            finally:
                plt.close(pairplot.fig)

    def show(self) -> None:
        plt.show()


def pairplot(df, cols: list):
    return MultivariateAnalysis(df, cols).run()