import logging
from abc import abstractmethod
import numpy as np

from lib.constants import TOL
from lib.ode_types import real_t, np_1D_real_arr
from lib.solver_context import SolverContext
from lib.ode_solver_result import RootSolverResult
from lib.ode_solver_function import ODEVarFunction
from lib.ode_solver_result import RootSolverSolution
from lib.ode_solver_monitor import (
    SolverMonitor,
    SolverMonitorState,
    ExecutionCode,
    ResidualMonitor,
    ResourceMonitor,
)

logger = logging.getLogger(__name__)


class RootFinder:
    def __init__(self, verbose=False):
        self.verbose = verbose
        self.ctx = SolverContext()
        self._set_basic_monitors()

    def add_monitor(self, monitor: SolverMonitor):
        self.ctx.add_monitor(monitor)
        logger.info("Solver monitor added.")

    def _set_basic_monitors(self):
        """Adds basic monitors (residual, maximum iterations)"""
        self.add_monitor(ResidualMonitor("Residual", self.ctx.get_residual))
        self.add_monitor(ResourceMonitor("Maximum Iterations", self.ctx.get_iter))

    def set_f(self, f: ODEVarFunction):
        self.f = f

    def solve(self, w_0: np_1D_real_arr) -> RootSolverSolution:
        self.n = len(w_0)
        self.I = np.eye(self.n, dtype=real_t)
        w = w_0

        # Reset solver progression
        self.ctx.reset()
        self.ctx.set(w_0)
        self.ctx.start()

        if self.verbose:
            logger.info("Initial value: %s", w)
            print(f"Initial value: {w}")

        # Iteration loop
        while True:
            # Set values
            w = self.iter(w)
            self.ctx.update(w)

            # Handle monitors
            monitor_result = self.ctx.evaluate_monitors()
            if monitor_result.code != ExecutionCode.CONTINUE:
                break

            if self.verbose:
                logger.info("Iteration %s: %s", self.ctx.iteration, w)
                print(f"Iteration {self.ctx.iteration+1}: {w}\n")

        # Handle monitor return code
        result = self.handle_monitor_result(monitor_result, RootSolverSolution(w))
        self.ctx.end()

        return result.solution

    def handle_monitor_result(
        self, monitor_result: SolverMonitorState, w: RootSolverSolution
    ) -> RootSolverResult:
        match monitor_result.code:
            case ExecutionCode.PASS:
                return RootSolverResult(
                    ExecutionCode.PASS,
                    w,
                    f"Root finder converged successfully to {w} in {self.ctx.iteration} iterations",
                )
            case ExecutionCode.FAIL:
                return RootSolverResult(ExecutionCode.FAIL, w, monitor_result.msg)
            case _:
                msg = monitor_result.msg
                result = RootSolverResult(ExecutionCode.FAIL, w, monitor_result.msg)
                return RootSolverResult(ExecutionCode.FAIL, w, monitor_result.msg)

    @abstractmethod
    def iter(self, w: np_1D_real_arr) -> np_1D_real_arr: ...


class NewtonRaphson(RootFinder):
    def __init__(self, jacobian_tol=TOL, verbose: bool = False):
        super().__init__(verbose)
        self.add_monitor(
            ResidualMonitor("Jacobian", lambda: self.jacobian, tol=jacobian_tol)
        )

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

    def solve(self, w_0: np_1D_real_arr) -> RootSolverSolution:
        if self.f_prime is None:
            raise ValueError("f_prime must be set before solving")
        self.jacobian = self.f_prime.eval(real_t(0), w_0)  # time must be included in w
        return super().solve(w_0)
