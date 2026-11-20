from dataclasses import dataclass
from enum import Enum
from typing import Callable
import time
import logging

from lib.ode_types import real_t, np_1D_real_arr

logger = logging.getLogger(__name__)


class SolverState(Enum):
    INITIALIZING = -1
    PENDING = 0
    SOLVING = 1
    SOLVED = 2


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

    # State
    state: SolverState

    def __init__(self):
        self.state = SolverState.INITIALIZING

    def set(self, x: np_1D_real_arr):
        """Sets initial x value"""
        if self.state == SolverState.INITIALIZING:
            self.iteration = 0
            self.x = x
            self.state = SolverState.PENDING
            return
        raise ValueError(f"Tried to set() while {self.state}")

    def start(self):
        """Starts solve timer"""
        if self.state == SolverState.PENDING:
            self.t_solve_start = time.time()
            self.state = SolverState.SOLVING
            return
        raise ValueError("Tried to start() while not PENDING")

    def update(self, x: np_1D_real_arr):
        """Tracks x while solve ongoing"""
        if self.state == SolverState.SOLVING:
            self.iteration += 1
            self.x_prev = self.x.copy()
            self.x = x.copy()
            self.elapsed_time = time.time() - self.t_solve_start
            return
        raise ValueError("Tried to update() while not SOLVING")

    def end(self):
        """Indicate solve completed"""
        if self.state == SolverState.SOLVING:
            self.t_solve_end = time.time()
            self.state = SolverState.SOLVED
            return
        raise ValueError("Tried to end() while not SOLVING")

    def reset(self):
        """Resets context for reuse"""
        if self.state != SolverState.SOLVED and self.state != SolverState.INITIALIZING:
            logger.warning(f"Solver context reset from state: %s", self.state)
        self.state = SolverState.INITIALIZING


@dataclass
class RootFinderContext(SolverContext):
    t: real_t
    h: real_t
    beta: np_1D_real_arr
    g: Callable

    def __init__(self):
        super().__init__()
        return
