import matplotlib.pyplot as plt

from data_analysis.analysis_base import Analysis, ResultState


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

    def plot(self) -> None:
        import seaborn as sns

        sns.pairplot(self.df[self.cols])

    def show(self) -> None:
        plt.show()


def pairplot(df, cols: list):
    return MultivariateAnalysis(df, cols).run()