from abc import ABC
import numpy as np
from typing import Callable
import logging

from lib.ode_types import real_t, scalar_t, np_1D_real_arr, np_2D_real_arr
from lib.ode_solver_params import ODESolverParams
from lib.ode_solver_function import ODELinearFunction
from lib.root_finder import RootFinder
from lib.ode_solver_check import (
    SolverCheck,
    CheckerResult,
    InvariantCode,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)


class ODESolver(ABC):
    """
    Solves equations of the form y' = f(t, y(t)) by advancing forward from t_0 to
    t_0 + t_star in increments of h.

    Fields:
        is_explicit: bool
        order: int
        params: ODESolverParams
    """

    def __init__(self, is_explicit: bool, order: int):
        self.is_explicit = is_explicit
        self.order = order
        self.checks: list[SolverCheck] = []

        if self.is_explicit:
            self._step = self._step_explicit
        else:
            self._step = self._step_implicit
            # self._step = self._step_implicit
        logger.info("Initialized.")

    def set_params(self, params: ODESolverParams):
        self.params = params

        # Modifies implicit function dispatch if linear
        if not self.is_explicit:
            f = params.f
            if isinstance(f, ODELinearFunction):
                self._step = lambda t, y, i: self._step_implicit_linear(t, y, i, f)

        logger.info("Parameters set.")

    def set_root_finder(self, root_finder: RootFinder):
        self.root_finder = root_finder
        self.root_finder.set_g(self._g)
        logger.info("Root finder set")

    def add_check(self, check: SolverCheck):
        self.checks.append(check)
        logger.info("Check added.")

    def clear_checks(self):
        self.checks = []
        logger.info("Checks cleared.")

    def solve_from_partial(
        self, y_i: np_2D_real_arr
    ) -> tuple[np_1D_real_arr, np_2D_real_arr]:
        """
        Continues solving ODE given a partial solution y_i
        - Required for bootstrapping in multistep methods
        - Potentially useful for situations where one solver is not universally
            preferred over the entire phase space

        Let:
            - n be the size of the given initialized solution
            - d be the dimension of the solution, y(T), at some time T

        Parameters:
            y_i (ndarray[n, d])

        Returns:
            tuple[ndarray[N], ndarray[N, d]]: (time vector t, full solution y)
        """
        logger.info("Solving...")
        if ODESolverParams is None:
            raise ValueError("Solver parameters have not been defined")

        len_yi = len(y_i)  # number of initial values given
        N = self.params.num_steps + 1  # total number of steps, incl. y_i

        y = np.zeros((N, self.params.dim_y), dtype=real_t)
        y[:len_yi, :] = y_i[:, :]
        t = np.zeros(N)
        t[:len_yi] = [self.params.h * i for i in range(len_yi)]

        for i in range(len_yi, N):
            y[i, :] = self._step(t, y, i)
            t[i] = self.params.t_0 + self.params.h * i
            for check in self.checks:
                result = check.handle(i, y[i, :])
                self.handle_checker_result(result)  # breaks execution if necessary

        logger.info("Solved.")
        return t, y

    def handle_checker_result(self, checker_result: CheckerResult) -> None:
        """
        Invariant failed -> break execution
        """
        if checker_result.code == InvariantCode.FAIL:
            logger.info(checker_result.msg)
            raise ValueError(checker_result.msg)

    def solve(self) -> tuple[np_1D_real_arr, np_2D_real_arr]:
        """
        Solves the ODE using the initial conditions from self.params.y_0
        """
        if self.params is None:
            raise ValueError("Solver parameters have not been defined")

        y_0 = np.array([self.params.y_0], dtype=real_t)
        t, y = self.solve_from_partial(y_0)

        return t, y

    _step: Callable[[np_1D_real_arr, np_2D_real_arr, int], np_1D_real_arr]
    """
    Is set to _step_explicit() or _step.implicit() at __init__() 
    depending on the value of is_explicit

    Calculates the value of y at the next timestep.

    Let:
        - N be the total number of steps
        - d be the dimension of the solution, y(T), at some time T

    Parameters:
        t (ndarray[N]): entire time array
        y (ndarray[N, d]): entire (partially solved) solution array
        i (int): current index to be solved

    Returns:
        ndarray[d]: Newly solved data point y[i]
    """

    def _beta(self, t: np_1D_real_arr, y: np_2D_real_arr, i: int) -> np_1D_real_arr: ...

    def _g(self, t: np_1D_real_arr, y: np_2D_real_arr, i: int) -> Callable: ...

    def _step_explicit(
        self, t: np_1D_real_arr, y: np_2D_real_arr, i: int
    ) -> np_1D_real_arr:
        """Explicit version of _step()"""
        # raise NotImplementedError("Explicit step not implemented")
        return self._beta(t, y, i)

    def _step_implicit(
        self, t: np_1D_real_arr, y: np_2D_real_arr, i: int
    ) -> np_1D_real_arr:
        """Implicit version of _step()"""
        if self.root_finder is None:
            raise ValueError(
                "Root finder must be set before solving nonlinear implicit method"
            )
        self.root_finder.set_beta(self._beta(t, y, i))
        self.root_finder.set_gi(i)
        result = self.root_finder.solve(t[i], y[i, :], self._beta(t, y, i))
        return result.value
        # raise NotImplementedError("Implicit step not implemented")

    def _step_implicit_linear(
        self, t: np_1D_real_arr, y: np_2D_real_arr, i: int, f: ODELinearFunction
    ) -> np_1D_real_arr:
        """Linear version of _step_implicit()"""
        raise NotImplementedError("Implicit linear step not implemented")

    # def _g(self, w: np_1D_real_arr): ...

    # def is_stable()

    # Calculate I + h\lambda A for linear problems?


class ForwardEuler(ODESolver):
    is_explicit = True
    order = 1

    def __init__(self):
        super().__init__(True, 1)
        return

    def _step_explicit(
        self, t: np_1D_real_arr, y: np_2D_real_arr, i: int
    ) -> np_1D_real_arr:
        return np.array(
            y[i - 1 : i, :]
            + self.params.h * self.params.f(t[i - 1 : i], y[i - 1 : i, :]),
            dtype=real_t,
        )


class BackwardEuler(ODESolver):
    # TODO
    #   - Implement general case. Root finding method?
    is_explicit = False
    order = 1

    def __init__(self):
        super().__init__(False, 1)
        return

    def _beta(self, t: np_1D_real_arr, y: np_2D_real_arr, i: int) -> np_1D_real_arr:
        return y[i, :]

    def _g(self, t: np_1D_real_arr, y: np_2D_real_arr, i: int) -> Callable:
        return self.params.f

    def _step_implicit_linear(
        self, t: np_1D_real_arr, y: np_2D_real_arr, i: int, f: ODELinearFunction
    ) -> np_1D_real_arr:
        y_n = y[i - 1 : i, :]
        t_new = t[i - 1 : i] + self.params.h
        f_tnew = f.f_t(t_new)

        I_hA = np.eye(self.params.dim_y) - (self.params.h * f.A)

        try:
            I_hA_inv = np.linalg.inv(I_hA)
        except np.linalg.LinAlgError:
            raise ValueError(f"(I - hA) is not invertible with h={self.params.h}")

        return I_hA_inv @ (y_n + self.params.h * f_tnew)[0]


class ThetaMethod(ODESolver):
    theta: real_t

    def __new__(cls, theta: scalar_t):
        if theta == 0:
            return ForwardEuler()  # Simpler evaluation
        elif theta == 1:
            return BackwardEuler()
        return super().__new__(cls)

    def __init__(self, theta: scalar_t):
        if theta < 0 or theta > 1:
            raise ValueError("theta must be in [0, 1]")

        self.theta = real_t(theta)

        is_explicit = theta == 0
        order = 2 if theta == 1.0 / 2 else 1

        super().__init__(is_explicit, order)

    def _step_implicit_linear(
        self, t: np_1D_real_arr, y: np_2D_real_arr, i: int, f: ODELinearFunction
    ) -> np_1D_real_arr:
        y_n = y[i - 1 : i, :][0]
        t_n = t[i - 1 : i]
        t_new = t_n + self.params.h
        f_tn = f.f_t(t_n)
        f_tnew = f.f_t(t_new)

        I = np.eye(self.params.dim_y)
        I_m_thA = I - self.params.h * self.theta * f.A
        I_p_tchA = I + self.params.h * (1 - self.theta) * f.A

        try:
            I_m_thA_inv = np.linalg.inv(I_m_thA)
        except np.linalg.LinAlgError:
            raise ValueError(f"(I - hA) is not invertible with h={self.params.h}")

        return (
            I_m_thA_inv
            @ (
                I_p_tchA @ y_n
                + self.params.h * ((1 - self.theta) * f_tn + self.theta * f_tnew)
            )[0]
        )


class TrapezoidalRule(ThetaMethod):
    def __new__(cls):
        return ThetaMethod(0.5)
