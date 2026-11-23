from enum import IntEnum
from dataclasses import dataclass
from typing import Callable
from abc import ABC, abstractmethod
import logging
import numpy as np

from lib.constants import TOL
from lib.ode_types import np_1D_real_arr, real_t, real_arg_t

logger = logging.getLogger(__name__)


class ExecutionCode(IntEnum):
    """
    == 0 : Continue
    > 0 : Stop
    max(list[ExecutionCode]) determines whether to stop
    """

    CONTINUE = 0
    PASS = 1
    FAIL = 2


@dataclass
class SolverMonitorState:
    code: ExecutionCode = ExecutionCode.CONTINUE
    msg: str = ""

    @staticmethod
    def aggregate(results: list["SolverMonitorState"]):
        codes = ExecutionCode(
            max([result.code for result in results], default=ExecutionCode.CONTINUE)
        )
        msgs = "\n".join([result.msg for result in results])
        return SolverMonitorState(codes, msgs)

    def update(self, new_code: ExecutionCode, new_msg: str = "") -> None:
        self.code = max(self.code, new_code)

        if new_msg:
            self.add_msg(new_msg)

    def add_msg(self, new_msg: str) -> None:
        self.msg = "\n".join(filter(None, (self.msg, new_msg)))

    def clear(self):
        self.code = ExecutionCode.CONTINUE
        self.msg = ""


class SolverMonitor[T: (real_t, np_1D_real_arr)](ABC):
    counter = 0

    def __init__(
        self,
        criteria_name: str,
        get_value: Callable[[], T],
        tol: real_arg_t = TOL,
        verbose=False,
    ):
        self.criteria_name = criteria_name
        self.tol = tol
        self.state = SolverMonitorState()

        self.id: int = -1  # untracked
        self.assign_id()

        self.verbose = verbose
        logger.info("%s Monitor (ID = %s): initialized.", self.criteria_name, self.id)

        self.get_value: Callable[[], T] = get_value
        self.compare_value: T | None = None

    def __del__(self):
        logger.info("%s Monitor (ID = %s): destroyed.", self.criteria_name, self.id)

    def assign_id(
        self,
    ):  # TODO Move into a monitor managing class to avoid global state
        SolverMonitor.counter += 1
        self.id = SolverMonitor.counter

    def set_compare_value(self, compare_value: T) -> None:
        """Explicitly sets compare_value (scalar)"""
        self.compare_value = compare_value

    def reset(self, tol=None) -> None:
        if tol is not None:
            self.tol = tol
        self.compare_value = None
        self.state.clear()

    @abstractmethod
    def evaluate(self, iter: int) -> SolverMonitorState: ...

    @abstractmethod
    def _compute_error(self, value: T) -> T: ...

    def __repr__(self) -> str:
        name = type(self).__name__
        return f"{name}(ID={self.id}; {self.criteria_name})"

    def passmsg(self, iter: int, value: T) -> str: ...
    def failmsg(self, iter: int, value: T) -> str: ...


class PhysicsMonitor(SolverMonitor):
    """
    Checks the state of a physical law.

    Features:
        - Tracks peak error

    Steps:
        1. Receives input (vector)
        3. Input transformed (scalar) and compared against stored quantity (scalar)
        4. Error is stored (scalar)
        5. Error is checked against tolerance (scalar)

    Result:
        Pass (error <  tol) -> CONTINUE
        Fail (error >= tol) -> FAIL

    Setup:
        1. Set compare_value (defaults to 0)
        2. Call evaluate() at iteration check
    """

    def __init__(
        self,
        criteria_name: str,
        get_value: Callable[[], np_1D_real_arr],
        evaluate_law: Callable[[np_1D_real_arr], real_t],
        tol: real_arg_t = TOL,
    ):
        super().__init__(criteria_name, get_value, tol)
        self.evaluate_law = evaluate_law
        self.peak_error: real_t = real_t(0)

    def derive_compare_value(self, y_compare: np_1D_real_arr) -> None:
        """Sets compare_value to result of evaluate_law(y_compare)"""
        compare_value = self.evaluate_law(y_compare)
        self.set_compare_value(compare_value)

    def _compute_error(self, value: real_t):
        if self.compare_value is None:
            raise ValueError("Compare_value must be set to compute error")
        return np.abs(value - self.compare_value)

    def evaluate(self, iter: int) -> SolverMonitorState:
        value = self.get_value()
        compare_value = self.evaluate_law(value)  # Input transformation
        error = self._compute_error(compare_value)
        self.peak_error = max(error, self.peak_error)  # Track peak error

        if error >= self.tol:
            self.state.update(ExecutionCode.FAIL, self.failmsg(iter, value))
        return self.state

    def failmsg(self, iter: int, value: np_1D_real_arr) -> str:
        string = f"{self}: Value exceeded threshold at iter={iter}."
        if self.verbose:
            string += f"\n\tValue: {value}, Tolerance: {self.tol}"
        return string


class ResidualMonitor(SolverMonitor):
    """
    Checks the decay of a residual.
    Use to demonstrate convergence.

    Features:
        - Automatically updates compare_value upon evaluation

    Steps:
        1. Receives input (vector)
        2. Input is compared against stored quantity (vector)
        3. Error is stored (vector)
        4. Error is interpreted as a scalar value
        5. Interpreted error is checked against tolerance (scalar)

    Result:
        Pass (error <  tol) -> PASS
        Fail (error >= tol) -> CONTINUE

    Setup:
        1. Set compare_value (defaults to 0)
        2. Call evaluate() at iteration check
    """

    def __init__(
        self,
        criteria_name: str,
        get_value: Callable[[], np_1D_real_arr],
        interpret_residual: Callable[[np_1D_real_arr], real_t] | None = None,
        tol: real_arg_t = TOL,
    ):
        super().__init__(criteria_name, get_value, tol)
        if interpret_residual is None:
            self.interpret_residual = np.linalg.norm
        else:
            self.interpret_residual = interpret_residual

    def _compute_error(self, value: np_1D_real_arr) -> np_1D_real_arr:
        if self.compare_value is None:
            raise ValueError("Compare_value must be set to compute error")
        return value - self.compare_value

    def evaluate(self, iter: int) -> SolverMonitorState:
        value = self.get_value()
        if self.compare_value is None:
            self.set_compare_value(value)  # first iteration
            return self.state

        error = self._compute_error(value)
        interpreted_error = self.interpret_residual(error)  # Error transformation

        if interpreted_error < self.tol:
            self.state.update(ExecutionCode.PASS, self.passmsg(iter, value))

        self.set_compare_value(value)  # Automatic update

        return self.state

    def passmsg(self, iter: int, value: np_1D_real_arr) -> str:
        string = f"{self}: Converged successfully in {iter} iterations"
        return string

    def failmsg(self, iter: int, value: np_1D_real_arr) -> str:
        return f"{self}: Did not converge successfully"


class ResourceMonitor(SolverMonitor):
    """
    Monitors the progress of the solver, stopping if limits are exceeded,
        e.g. iterations, time.
    Use to prevent infinite loops or excessive use of power/time

    Steps:
        1. Receives input (scalar)
        2. Input is compared against stored quantity (scalar)
        3. Error is stored (scalar)
        4. Interpreted error is checked against tolerance (scalar)

    Result:
        Pass (error <  threshold) -> CONTINUE
        Fail (error >= threshold) -> FAIL

    Setup:
        1. Set compare_value (defaults to 0)
        2. Call evaluate() at iteration check
    """

    def __init__(
        self,
        criteria_name: str,
        get_value: Callable[[], real_t],
    ):
        super().__init__(criteria_name, get_value, 0)
        self.compare_value: real_t = real_t(0)

    def _compute_error(self, value: real_t):
        if self.compare_value is None:
            raise ValueError("Compare_value must be set to compute error")
        return value - self.compare_value

    def evaluate(self, iter: int) -> SolverMonitorState:
        value = self.get_value()
        error = self._compute_error(value)

        if error >= 0:
            self.state.update(ExecutionCode.FAIL, self.failmsg(iter, value))

        return self.state

    def failmsg(self, iter: int, value: real_t) -> str:
        string = f"{self}: Resource exceeded threshold at iter={iter}."
        return string


class StagnationMonitor(SolverMonitor):
    """
    Checks the stagnation of a solution.

    Features:
        - Automatically updates compare_value upon evaluation

    Steps:
        1. Receives input (vector)
        2. Input is compared against stored quantity (vector)
        3. Error is stored (vector)
        4. Error is interpreted as a scalar value
        5. Interpreted error is checked against tolerance (scalar)

    Result:
        Pass (error < tol) -> FAIL
        Fail (error >= tol) -> CONTINUE

    Setup:
        1. Set compare_value (defaults to 0)
        2. Call evaluate() at iteration check
    """

    def __init__(
        self,
        criteria_name: str,
        get_value: Callable[[], np_1D_real_arr],
        interpret_residual: Callable[[np_1D_real_arr], real_t] | None = None,
        tol: real_arg_t = TOL,
    ):
        super().__init__(criteria_name, get_value, tol)
        if interpret_residual is None:
            self.interpret_residual = np.linalg.norm
        else:
            self.interpret_residual = interpret_residual

    def _compute_error(self, value: np_1D_real_arr) -> np_1D_real_arr:
        if self.compare_value is None:
            raise ValueError("Compare_value must be set to compute error")
        return value - self.compare_value

    def evaluate(self, iter: int) -> SolverMonitorState:
        value = self.get_value()
        error = self._compute_error(value)
        interpreted_error = self.interpret_residual(error)  # Error transformation

        if interpreted_error < self.tol:
            self.state.update(ExecutionCode.FAIL, self.failmsg(iter, value))

        self.set_compare_value(value)  # Automatic update

        return self.state

    def failmsg(self, iter: int, value: np_1D_real_arr) -> str:
        return f"{self}: Solution stagnated."
