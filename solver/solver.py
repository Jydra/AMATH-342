import logging
from abc import abstractmethod
import numpy as np

from lib.solver.constants import TOL
from lib.solver.types import real_t, np_1D_real_arr
from lib.solver.context import SolverContext
from lib.solver.status import ControlFlowSignal, SolverStatus
from lib.solver.result import SolverResult
from lib.solver.solution import SolverSolution
from lib.solver.monitor import (
    SolverMonitor,
)

logger = logging.getLogger(__name__)


class Solver[SolutionType: SolverSolution, ResultType: SolverResult]:
    solution_cls: type[SolutionType]
    result_cls: type[ResultType]

    def __init__(self):
        self.ctx = SolverContext()
        self.solution = self.solution_cls()

    def add_monitor(self, monitor: SolverMonitor):
        logger.info("Attaching solver monitor to RootFinder context.")
        self.ctx.add_monitor(monitor)

    def handle_monitor_result(self, status: SolverStatus) -> ResultType:
        result = self.result_cls(self.solution, status)
        match status.action:
            case ControlFlowSignal.COMPLETE:
                result.status.add_msg(self.complete_msg)
            case ControlFlowSignal.ABORT:
                result.status.add_msg(self.abort_msg)
            case _:
                pass
        return result

    @property
    def complete_msg(self) -> str:
        msg = "Solver completed successfully."
        return msg

    @property
    def abort_msg(self) -> str:
        msg = "Solver aborted with errors."
        return msg

    @abstractmethod
    def iter(self, w: np_1D_real_arr) -> np_1D_real_arr: ...
