import matplotlib.pyplot as plt

from analysis.analysis_base import Analysis
from shared_utils.results import ResultsWriter


class MultivariateAnalysis(Analysis[None]):
    def __init__(self, df, cols: list):
        self.df = df
        self.cols = cols

    def _get_result_state(self) -> None:
        return None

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