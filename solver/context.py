"""Contains progression information about solver, i.e.
- temporary solution variables (residauls, iteration number etc.)
- profiling (time elapsed, etc)
- solver state machine state (SolverPhase)
- monitors (list[SolverMonitor])
- Monitor error aggregation/handling (SolverStatus)
"""

from dataclasses import dataclass
from enum import Enum, auto
import time
import logging
import numpy as np

from lib.solver.types import np_1D_real_arr
from lib.solver.status import SolverStatus
from lib.solver.monitor import SolverMonitor

# from lib.solver.solution import SolverSolution

logger = logging.getLogger(__name__)


class SolverPhase(Enum):
    INITIALIZING = auto()
    PENDING = auto()
    SOLVING = auto()
    SOLVED = auto()


@dataclass
class SolverContext:
    # Solver Variables
    iteration: int
    x: np_1D_real_arr
    x_prev: np_1D_real_arr

    # Profiling
    t_solve_start: float
    elapsed_time: float
    t_solve_end: float

    # Solution
    # solution: SolutionClass

    # Phase
    phase: SolverPhase

    # Monitors
    monitors: list[SolverMonitor]
    status: SolverStatus

    def __init__(self):
        self.phase = SolverPhase.INITIALIZING  # State machine enum
        self.monitors = []
        self.status = SolverStatus()  # Monitor report aggregation + handling

        ########################################
        self.iteration = 0
        self.x = np.array([0])
        self.x_prev = np.array([0])
        self.t_solve_start = 0
        self.t_solve_end = 0
        self.elapsed_time = 0

    def set(self, x_0: np_1D_real_arr):
        """Sets initial x value"""
        if self.phase == SolverPhase.INITIALIZING:
            self.iteration = 0
            self.x = x_0
            self.x_prev = x_0
            self.phase = SolverPhase.PENDING
            return
        raise ValueError(f"Tried to set() while {self.phase}")

    def start(self):
        """Starts solve timer"""
        if self.phase == SolverPhase.PENDING:
            self.t_solve_start = time.time()
            self.phase = SolverPhase.SOLVING
            return
        raise ValueError("Tried to start() while not PENDING")

    def update(self, x: np_1D_real_arr):
        """Tracks x while solve ongoing"""
        if self.phase == SolverPhase.SOLVING:
            self.iteration += 1
            self.x_prev = self.x
            self.x = x
            self.elapsed_time = time.time() - self.t_solve_start
            self.status = self.evaluate_monitors()
            return
        raise ValueError("Tried to update() while not SOLVING")

    def end(self):
        """Indicate solve completed"""
        if self.phase == SolverPhase.SOLVING:
            self.t_solve_end = time.time()
            self.phase = SolverPhase.SOLVED
            return
        raise ValueError("Tried to end() while not SOLVING")

    def reset(self):
        """Resets context for reuse"""
        if self.phase != SolverPhase.SOLVED and self.phase != SolverPhase.INITIALIZING:
            logger.warning(f"Solver context reset from phase: %s", self.phase)
        self.phase = SolverPhase.INITIALIZING
        for monitor in self.monitors:
            monitor.reset()

    def get_iter(self) -> int:
        return self.iteration

    def get_residual(self) -> np_1D_real_arr:
        return self.x - self.x_prev

    def add_monitor(self, monitor: SolverMonitor):
        self.monitors.append(monitor)
        logger.info("Solver monitor added.")

    def evaluate_monitors(self) -> SolverStatus:
        return SolverStatus.aggregate(
            [monitor.evaluate(self.iteration) for monitor in self.monitors]
        )
