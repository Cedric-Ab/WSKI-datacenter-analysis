from abc import ABC, abstractmethod
from typing import Any, Generic, Protocol, TypeVar, runtime_checkable

ResultT = TypeVar("ResultT")
ResultT_co = TypeVar("ResultT_co", covariant=True)


class ResultState(Protocol[ResultT_co]):
    def to_unmodifiable(self) -> ResultT_co: ...


@runtime_checkable
class PlottingCapability(Protocol):
    def plot(self) -> None: ...

    def show(self) -> None: ...


@runtime_checkable
class ReportingCapability(Protocol):
    def report(self) -> None: ...


class Analysis(ABC, Generic[ResultT]):
    @abstractmethod
    def _get_result_state(self) -> ResultState[ResultT]: ...

    @abstractmethod
    def calculate(self, *args: Any, **kwargs: Any) -> ResultT | None: ...

    @property
    def results(self) -> ResultT:
        return self._get_result_state().to_unmodifiable()

    def run(self, *args: Any, **kwargs: Any) -> ResultT:
        self.calculate(*args, **kwargs)
        plotting = self if isinstance(self, PlottingCapability) else None
        reporting = self if isinstance(self, ReportingCapability) else None
        if plotting is not None:
            plotting.plot()
        if reporting is not None:
            reporting.report()
        if plotting is not None:
            plotting.show()
        return self.results
