from typing import Callable
from abc import abstractmethod
import logging

from lib.ode_types import np_1D_real_arr, real_arg_t

logger = logging.getLogger(__name__)


class SolverCheck:
    def __init__(
        self,
        tol: real_arg_t = 1e-10,
        stop_exec: bool = True,
    ):
        self.tol = tol
        self.stop_exec = stop_exec

    @abstractmethod
    def handle(self, iter: int, y: np_1D_real_arr): ...

    @abstractmethod
    def failmsg(self, value: np_1D_real_arr | None) -> str: ...


class ConservationLaw(SolverCheck):
    def __init__(
        self,
        qty_name: str,
        f: Callable,
        y_i: real_arg_t | np_1D_real_arr,
        tol: real_arg_t = 1e-10,
        stop_exec: bool = True,
    ):
        super().__init__(tol, stop_exec)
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

    def handle(self, iter: int, y: np_1D_real_arr):
        if self.validate(y):
            return
        msg = self.failmsg(y)
        logger.warning("(Iteration %s): %s", iter, msg)
        if self.stop_exec:
            raise ValueError(f"(Iteration {iter}) {msg}")
