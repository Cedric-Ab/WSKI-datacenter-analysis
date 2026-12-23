from dataclasses import FrozenInstanceError, dataclass
import unittest

from analysis.analysis_base import Analysis


@dataclass(frozen=True)
class _ResultSnapshot:
    value: object | None


class _MutableResultState:
    def __init__(self):
        self.value = None

    def to_unmodifiable(self) -> _ResultSnapshot:
        return _ResultSnapshot(self.value)


class AnalysisBaseTests(unittest.TestCase):
    def test_calculate_is_abstract_and_no_op_must_be_explicit(self):
        class MissingCalculate(Analysis[_ResultSnapshot]):
            def __init__(self):
                self._state = _MutableResultState()

            def _get_result_state(self):
                return self._state

        with self.assertRaises(TypeError):
            MissingCalculate()

        class NoOpAnalysis(Analysis[_ResultSnapshot]):
            def __init__(self):
                self._state = _MutableResultState()

            def _get_result_state(self):
                return self._state

            def calculate(self):
                pass

        analysis = NoOpAnalysis()

        self.assertIsNone(analysis.calculate())
        self.assertFalse(hasattr(analysis, "report"))
        self.assertEqual(analysis.run(), _ResultSnapshot(None))

    def test_analysis_without_result_state_returns_none(self):
        class StatelessAnalysis(Analysis[None]):
            def _get_result_state(self):
                return None

            def calculate(self):
                pass

        analysis = StatelessAnalysis()

        self.assertIsNone(analysis.results)
        self.assertIsNone(analysis.run())

    def test_run_calculates_and_reports_without_plotting(self):
        events = []

        class ReportOnlyAnalysis(Analysis[_ResultSnapshot]):
            def __init__(self):
                self._state = _MutableResultState()
                self.calculated_result = None

            def _get_result_state(self):
                return self._state

            def calculate(self, value):
                events.append("calculate")
                self._state.value = value
                self.calculated_result = self.results
                return self.calculated_result

            def report(self):
                events.append("report")

        analysis = ReportOnlyAnalysis()
        result = analysis.run("result")

        self.assertEqual(result, _ResultSnapshot("result"))
        self.assertIsNot(result, analysis.calculated_result)
        self.assertEqual(events, ["calculate", "report"])

    def test_run_checks_plotting_capability_and_preserves_order(self):
        events = []

        class PlottableAnalysis(Analysis[_ResultSnapshot]):
            def __init__(self):
                self._state = _MutableResultState()

            def _get_result_state(self):
                return self._state

            def calculate(self):
                events.append("calculate")
                self._state.value = 42
                return self.results

            def plot(self):
                events.append("plot")

            def report(self):
                events.append("report")

            def show(self):
                events.append("show")

        result = PlottableAnalysis().run()

        self.assertEqual(result, _ResultSnapshot(42))
        self.assertEqual(events, ["calculate", "plot", "report", "show"])

    def test_run_forwards_writer_to_plot_and_report_without_showing_again(self):
        events = []
        writer = object()

        class WriterAwareAnalysis(Analysis[_ResultSnapshot]):
            def __init__(self):
                self._state = _MutableResultState()

            def _get_result_state(self):
                return self._state

            def calculate(self):
                events.append("calculate")

            def plot(self, writer=None):
                events.append(("plot", writer))

            def report(self, writer=None):
                events.append(("report", writer))

            def show(self):
                events.append("show")

        result = WriterAwareAnalysis().run(writer=writer)

        self.assertEqual(result, _ResultSnapshot(None))
        self.assertEqual(events, ["calculate", ("plot", writer), ("report", writer)])

    def test_run_supports_plotting_without_reporting(self):
        events = []

        class PlotOnlyAnalysis(Analysis[_ResultSnapshot]):
            def __init__(self):
                self._state = _MutableResultState()

            def _get_result_state(self):
                return self._state

            def calculate(self):
                events.append("calculate")
                self._state.value = "plotted"

            def plot(self):
                events.append("plot")

            def show(self):
                events.append("show")

        result = PlotOnlyAnalysis().run()

        self.assertEqual(result, _ResultSnapshot("plotted"))
        self.assertEqual(events, ["calculate", "plot", "show"])

    def test_results_are_fresh_unmodifiable_snapshots_of_mutable_state(self):
        class StatefulAnalysis(Analysis[_ResultSnapshot]):
            def __init__(self):
                self._state = _MutableResultState()

            def _get_result_state(self):
                return self._state

            def calculate(self, value):
                self._state.value = value
                return self.results

            def report(self):
                pass

        analysis = StatefulAnalysis()
        first_result = analysis.calculate("first")
        first_snapshot = analysis.results
        analysis._state.value = "updated"
        updated_snapshot = analysis.results

        self.assertIsNot(first_result, first_snapshot)
        self.assertIsNot(first_snapshot, updated_snapshot)
        self.assertEqual(first_snapshot.value, "first")
        self.assertEqual(updated_snapshot.value, "updated")
        with self.assertRaises(FrozenInstanceError):
            first_snapshot.value = "changed"
        self.assertEqual(analysis.results.value, "updated")


if __name__ == "__main__":
    unittest.main()