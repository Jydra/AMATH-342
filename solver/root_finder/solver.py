import logging
from abc import abstractmethod
import numpy as np

from lib.solver.constants import TOL, MAX_ITER
from lib.solver.types import real_t, np_1D_real_arr
from lib.solver.context import SolverContext
from lib.solver.status import ControlFlowSignal, SolverStatus
from lib.solver.result import RootSolverResult
from lib.solver.function import ODEVarFunction
from lib.solver.root_finder.solution import RootSolverSolution
from lib.solver.solver import Solver
from lib.solver.monitor import (
    SolverMonitor,
    ResidualMonitor,
    ResourceMonitor,
)

logger = logging.getLogger(__name__)


class RootFinder(Solver):
    solution_cls = RootSolverSolution
    result_cls = RootSolverResult

    def __init__(self, verbose=False):
        super().__init__()
        self.verbose = verbose
        self._create_basic_monitors()

    def _create_basic_monitors(self):
        self.residual_monitor = ResidualMonitor("Residual", self.ctx.get_residual)
        self.add_monitor(self.residual_monitor)

        self.max_iter_monitor = ResourceMonitor("Maximum Iterations", self.ctx.get_iter)
        self.add_monitor(self.max_iter_monitor)

    def _set_basic_monitors(self):
        """Sets basic monitors (residual, maximum iterations)"""
        logger.info("Setting basic monitors...")
        self.max_iter_monitor.set_compare_value(MAX_ITER)

    def set_f(self, f: ODEVarFunction):
        self.f = f

    def solve(self, w_0: np_1D_real_arr) -> RootSolverResult:
        n = len(w_0)
        self.I = np.eye(n, dtype=real_t)

        # Reset solver progression
        self.ctx.reset()
        self._set_basic_monitors()
        self.ctx.set(w_0)
        self.ctx.start()
        self.solution.initialize(w_0)

        if self.verbose:
            logger.info("Initial value: %s", w_0)
        # Iteration loop
        while True:
            # Set values
            w = self.iter(self.solution.current)
            self.ctx.update(w)
            self.solution.update(w)
            if self.ctx.status.should_stop:
                break

            if self.verbose:
                logger.info("Iteration %s: %s", self.ctx.iteration, w)

        # Handle monitor return code
        result = self.handle_monitor_result(self.ctx.status)
        self.ctx.end()

        return result

    @property
    def complete_msg(self) -> str:
        msg = f"Root finder converged successfully to {self.solution.x} in {self.ctx.iteration} iterations"
        return msg

    @property
    def abort_msg(self) -> str:
        msg = f"Root finder aborting..."
        return msg

    @abstractmethod
    def iter(self, w: np_1D_real_arr) -> np_1D_real_arr: ...


class NewtonRaphson(RootFinder):
    def __init__(self, jacobian_tol=TOL, verbose: bool = False):
        super().__init__(verbose)
        self.jacobian_monitor = ResidualMonitor(
            "Jacobian", lambda: self.jacobian, tol=jacobian_tol
        )
        self.add_monitor(self.jacobian_monitor)

    def set_f(self, f: ODEVarFunction):
        if f.f_prime is None:
            raise ValueError("Newton method requires function to have a Jacobian.")
        self.f_prime = f.f_prime
        return super().set_f(f)

    def iter(self, w: np_1D_real_arr) -> np_1D_real_arr:
        self.jacobian = self.f_prime.eval(real_t(0), w)  # time must be included in w
        F_prime_inv = np.linalg.inv(self.jacobian)
        F_w = (self.f.eval(w)).T
        diff = F_prime_inv @ F_w
        result = w - diff.T
        return result

    def solve(self, w_0: np_1D_real_arr) -> RootSolverResult:
        if self.f_prime is None:
            raise ValueError("f_prime must be set before solving")
        w_0 = np.array(w_0)
        self.jacobian = self.f_prime.eval(real_t(0), w_0)  # time must be included in w
        return super().solve(w_0)
