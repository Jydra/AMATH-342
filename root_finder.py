import logging
from abc import abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable
import numpy as np

from lib.constants import TOL
from lib.ode_types import real_t, np_1D_real_arr, real_arg_t
from lib.solver_context import SolverContext
from lib.ode_solver_monitor import SolverMonitorState, ExecutionCode, ResidualMonitor

logger = logging.getLogger(__name__)


class RootFinderCode(Enum):
    PASS = 0
    FAIL = 1


@dataclass(frozen=True)
class RootFinderParams:
    t: real_t
    h: real_t
    beta: np_1D_real_arr
    g: Callable


@dataclass(frozen=True)
class RootFinderResult:
    code: RootFinderCode
    value: np_1D_real_arr
    msg: str


class RootFinder:
    def __init__(self, verbose=False):
        self.monitors = []
        self.verbose = verbose
        self.ctx = SolverContext()

    def set_params(self, params: RootFinderParams):
        self.params = params

    def set_f_prime(self, f_prime: Callable):
        self.f_prime = f_prime

    def solve(self, w_0: np_1D_real_arr) -> RootFinderResult:
        if self.params is None:
            raise ValueError("Parameters must be set before solving")

        self.n = len(w_0)
        self.I = np.eye(self.n, dtype=real_t)
        w = w_0

        # Reset solver progression
        self.ctx.reset()
        self.ctx.set(w_0)
        self.ctx.start()

        # Prime monitors
        # for monitor in self.monitors:
        #     monitor.set_compare_value()

        if self.verbose:
            logger.info("Initial value: %s", w)
            print(f"Initial value: {w}")

        # Iteration loop
        while True:
            # Set values
            w = self.iter(w)
            self.ctx.update(w)

            # Handle monitors
            monitor_result = SolverMonitorState.aggregate(
                [monitor.evaluate() for monitor in self.monitors]
            )
            if monitor_result.code != ExecutionCode.CONTINUE:
                break

            if self.verbose:
                logger.info("Iteration %s: %s", self.ctx.iteration, w)
                print(f"Iteration {self.ctx.iteration+1}: {w}\n")

        # Stop root finder progression
        self.ctx.end()

        # Handle monitor return code
        match monitor_result.code:
            case ExecutionCode.FAIL:
                result = RootFinderResult(RootFinderCode.FAIL, w, monitor_result.msg)
            case ExecutionCode.PASS:
                result = RootFinderResult(
                    RootFinderCode.PASS,
                    w,
                    f"Root finder converged successfully to {w} in {self.ctx.iteration} iterations",
                )

        # Reset monitors
        for monitor in self.monitors:
            monitor.reset()

        # Log
        # print("Iterations:", self.ctx.iteration)
        return result

    @abstractmethod
    def iter(self, w: np_1D_real_arr) -> np_1D_real_arr: ...


class NewtonRaphson(RootFinder):
    def __init__(self, gradient_tol=TOL, verbose: bool = False):
        super().__init__(verbose)
        self.monitors.append(
            ResidualMonitor(
                "Gradient", lambda: self.gradient, self.ctx, tol=gradient_tol
            )
        )

    def set_params(self, params: RootFinderParams):
        return super().set_params(params)

    def iter(self, w: np_1D_real_arr) -> np_1D_real_arr:
        self.gradient = self.f_prime(self.params.t, w)

        if self.n == 1:
            F_prime_inv = (1 - self.params.h * self.gradient) ** (-1)
        else:
            F_prime_inv = np.linalg.inv(self.I - self.params.h * self.gradient)
        F_w = (w - self.params.beta - self.params.h * self.params.g(w)).T
        diff = F_prime_inv @ F_w
        result = w - diff.T
        return result

    def solve(self, w_0: np_1D_real_arr) -> RootFinderResult:
        if self.set_f_prime is None:
            raise ValueError("f_prime must be set before solving")
        return super().solve(w_0)
