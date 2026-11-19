from enum import Enum
from dataclasses import dataclass
from typing import Callable
from abc import abstractmethod
import logging
import numpy as np

from lib.constants import TOL
from lib.ode_types import np_1D_real_arr, real_arg_t

logger = logging.getLogger(__name__)


class ControlFlowCode(Enum): ...


class InvariantCode(ControlFlowCode):
    PASS = 0
    FAIL = 1


class ConvergenceCode(ControlFlowCode):
    PASS = 0
    FAIL = 1
    CONTINUE = 2


@dataclass(frozen=True)
class CheckerResult:
    code: ControlFlowCode
    msg: str = ""


class SolverCheck:
    def __init__(
        self,
        tol: real_arg_t = 1e-10,
    ):
        self.tol = tol

    @abstractmethod
    def handle(self, iter: int, y: np_1D_real_arr) -> CheckerResult: ...

    @abstractmethod
    def failmsg(self, value: np_1D_real_arr | None) -> str: ...


class ConservationLaw(SolverCheck):
    """
    Checks whether energy is conserved
    """

    def __init__(
        self,
        qty_name: str,
        f: Callable,
        y_i: real_arg_t | np_1D_real_arr,
        tol: real_arg_t = TOL,
    ):
        super().__init__(tol)
        self.qty_name = qty_name
        self.f = f
        self.quantity = self.f(y_i)
        self.max_dev = 0

    def compute(self, y: np_1D_real_arr):
        return self.f(y)

    def validate(self, y: np_1D_real_arr) -> bool:
        err = abs(self.compute(y) - self.quantity)
        self.maxdev = max(err, self.max_dev)
        return err < self.tol

    def failmsg(self, value: np_1D_real_arr | None = None):
        string = f"{self.qty_name} was not conserved."
        if value is not None:
            string += f"\n Expected: {self.quantity} \n Got: {self.compute(value)}\n Error: {abs(self.f(value) - self.quantity)}"
        return string

    def handle(self, iter: int, y: np_1D_real_arr) -> CheckerResult:
        if self.validate(y):
            return CheckerResult(InvariantCode.PASS)
        return CheckerResult(InvariantCode.FAIL, self.failmsg(y))
        # logger.warning("(Iteration %s): %s", iter, msg)
        # if self.stop_exec:
        #     raise ValueError(f"(Iteration {iter}) {msg}")


class ConvergenceCheck(SolverCheck):
    def __init__(
        self,
        qty_name: str,
        y_0: np_1D_real_arr,
        max_iter: int,
        eval: Callable | None = None,
        tol: real_arg_t = TOL,
    ):
        super().__init__(tol)
        if max_iter <= 0:
            raise ValueError("max_iter must be greater than 0")
        self.qty_name: str = qty_name
        self.y_prev: np_1D_real_arr = y_0
        self.max_iter: int = max_iter
        if eval is None:
            self.eval = ConvergenceCheck.standard_eval
        else:
            self.eval: Callable = eval

    @staticmethod
    def standard_eval(y: np_1D_real_arr, y_prev: np_1D_real_arr):
        return np.linalg.norm(y - y_prev)

    def handle(self, iter: int, y: np_1D_real_arr) -> CheckerResult:
        result = self.eval(y, self.y_prev)
        self.y_prev = y
        if iter < self.max_iter:
            if result >= self.tol:
                return CheckerResult(ConvergenceCode.CONTINUE)
            if result < self.tol:
                return CheckerResult(ConvergenceCode.PASS, self.passmsg())
        return CheckerResult(ConvergenceCode.FAIL, self.failmsg(result))

    def set_value(self, y: np_1D_real_arr):
        self.y_prev = y

    def passmsg(self) -> str:
        return f"{self.qty_name} converged successfully"

    def failmsg(self, value: np_1D_real_arr | None) -> str:
        return f"{self.qty_name} did not converge: {value}"
