from abc import ABC, abstractmethod
from typing import Any, Generic, Protocol, TypeVar, runtime_checkable

from shared_utils.results import ResultsWriter

ResultT = TypeVar("ResultT")
ResultT_co = TypeVar("ResultT_co", covariant=True)


class ResultState(Protocol[ResultT_co]):
    def to_unmodifiable(self) -> ResultT_co: ...


@runtime_checkable
class PlottingCapability(Protocol):
    def plot(self, writer: ResultsWriter | None = None) -> None: ...

    def show(self) -> None: ...


@runtime_checkable
class ReportingCapability(Protocol):
    def report(self, writer: ResultsWriter | None = None) -> None: ...


class Analysis(ABC, Generic[ResultT]):
    @abstractmethod
    def _get_result_state(self) -> ResultState[ResultT] | None: ...

    @abstractmethod
    def calculate(self, *args: Any, **kwargs: Any) -> ResultT | None: ...

    @property
    def results(self) -> ResultT | None:
        result_state = self._get_result_state()
        return None if result_state is None else result_state.to_unmodifiable()

    def run(
        self,
        *args: Any,
        writer: ResultsWriter | None = None,
        **kwargs: Any,
    ) -> ResultT | None:
        self.calculate(*args, **kwargs)
        plotting = self if isinstance(self, PlottingCapability) else None
        reporting = self if isinstance(self, ReportingCapability) else None
        if plotting is not None:
            if writer is None:
                plotting.plot()
            else:
                plotting.plot(writer=writer)
        if reporting is not None:
            if writer is None:
                reporting.report()
            else:
                reporting.report(writer=writer)
        if plotting is not None and writer is None:
            plotting.show()
        return self.results
