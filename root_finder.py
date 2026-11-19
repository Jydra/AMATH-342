import logging
from abc import abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable
import numpy as np

from lib.ode_types import real_t, np_1D_real_arr, real_arg_t
from lib.ode_solver_check import ConvergenceCheck, ConvergenceCode

logger = logging.getLogger(__name__)


class RootFinderCode(Enum):
    PASS = 0
    FAIL = 1


@dataclass(frozen=True)
class RootFinderResult:
    code: RootFinderCode
    value: np_1D_real_arr
    msg: str


class RootFinder:
    def __init__(self, convergence_check: ConvergenceCheck, verbose=False):
        self.convergence_check = convergence_check
        self.verbose = verbose

    # Group into RootFinderParams
    def set_h(self, h: real_arg_t):
        if h <= 0:
            raise ValueError("h must be greater than 0")
        self.h = h

    # Group into RootFinderParams
    def set_g(self, g: Callable):
        self.g = g

    def set_gi(self, g_i: int):
        self.g_i = g_i

    def set_beta(self, beta: np_1D_real_arr):
        self.beta = beta
        self.n = len(beta)

    def solve(
        self, t: real_t, w_0: np_1D_real_arr, beta: np_1D_real_arr
    ) -> RootFinderResult:
        if self.h is None:
            raise ValueError("h must be set before solving")
        if self.g is None:
            raise ValueError("g must be set before solving")

        self.n = len(w_0)
        self.I = np.eye(self.n, dtype=real_t)
        w = w_0
        self.convergence_check.set_value(w_0)
        i = 0
        if self.verbose:
            logger.info("Initial value: %s", w)
            print(f"Initial value: {w}")
        for i in range(self.convergence_check.max_iter):
            w_new = self.iter(t, w, beta)
            result = self.convergence_check.handle(i, w_new)

            if self.verbose:
                logger.info("Iteration %s: %s", i, w_new)
                print(f"Iteration {i+1}: {w_new}\n")

            match result.code:
                case ConvergenceCode.PASS:
                    logger.debug(result.msg)
                    break
                case ConvergenceCode.FAIL:
                    logger.info(result.msg)
                    return RootFinderResult(
                        RootFinderCode.FAIL, w, "Root finder failed to converge"
                    )
            w = w_new
        result = RootFinderResult(
            RootFinderCode.PASS,
            w,
            f"Root finder converged successfully to {w} in {i + 1}/{self.convergence_check.max_iter} iterations",
        )
        return result

    @abstractmethod
    def iter(
        self, t: real_t, w: np_1D_real_arr, beta: np_1D_real_arr
    ) -> np_1D_real_arr: ...


class NewtonMethod(RootFinder):
    def __init__(
        self,
        convergence_check: ConvergenceCheck,
        verbose: bool = False,
    ):
        super().__init__(convergence_check, verbose)

    def set_f(self, f: Callable):
        self.f = f

        def g(self, y: np_1D_real_arr):
            return 1 / self.h * (self.f(y) - y - self.beta)

        self.g = g

    def set_f_prime(self, f_prime: Callable):
        self.f_prime = f_prime

    def F_prime(self, t: real_t, y: np_1D_real_arr):
        return self.I - self.h * self.f_prime(t, y)

    def iter(
        self, t: real_t, w: np_1D_real_arr, beta: np_1D_real_arr
    ) -> np_1D_real_arr:
        if self.n == 1:
            F_prime_inv = self.f_prime(t, w) ** (-1)
        else:
            F_prime_inv = np.linalg.inv(self.F_prime(t, w))
        F_w = (w - self.beta - self.h * self.g(t, w, self.g_i)([t], [w])).T
        diff = F_prime_inv @ F_w
        result = w - diff.T
        # if self.verbose:
        #     print(f"J(x): {self.I - self.h * self.g_prime(w)}")
        #     print(f"f(x): {-(w.T - beta.T - self.h * self.g(w).T)}")
        return result

    def solve(
        self, t: real_t, w_0: np_1D_real_arr, beta: np_1D_real_arr
    ) -> RootFinderResult:
        if self.set_f_prime is None:
            raise ValueError("f_prime must be set before solving")
        return super().solve(t, w_0, beta)
