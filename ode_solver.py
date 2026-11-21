from abc import ABC
import numpy as np
from typing import Callable
from dataclasses import dataclass
import logging
import time

from lib.ode_types import real_t, scalar_t, np_1D_real_arr, np_2D_real_arr
from lib.ode_solver_params import ODESolverParams
from lib.ode_solver_function import ODELinearFunction, ODEVarFunction, Jacobian
from lib.root_finder import RootFinder
from lib.solver_context import SolverContext
from lib.ode_solver_monitor import SolverMonitor, SolverMonitorState, ExecutionCode
from lib.root_finder import RootFinderParams

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SolverSolution:
    t: np_1D_real_arr
    y: np_2D_real_arr


@dataclass
class SolverResult:
    code: ExecutionCode
    solution: SolverSolution
    msg: str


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
        self.monitors: list[SolverMonitor] = []
        self.ctx = SolverContext()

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
        logger.info("Root finder set")

    def add_monitor(self, monitor: SolverMonitor):
        self.monitors.append(monitor)
        logger.info("Solver monitor added.")

    def clear_monitors(self):
        self.monitors.clear()
        logger.info("Solver monitors cleared.")

    def solve_from_partial(self, y_i: np_2D_real_arr) -> SolverResult:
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

        # if self.params.f.f_prime is not None:  # set f_prime for NewtonMethod()
        #     self.root_finder.set_f_prime(self.params.f.f_prime)

        y = np.zeros((N, self.params.dim_y), dtype=real_t)
        y[:len_yi, :] = y_i[:, :]
        t = np.zeros(N)
        t[:len_yi] = [self.params.h * i for i in range(len_yi)]

        monitor_result = SolverMonitorState()

        self.ctx.reset()
        self.ctx.set(y[len_yi - 1])
        self.ctx.start()

        # Iteration loop
        for i in range(len_yi, N):
            t[i] = self.params.t_0 + self.params.h * i
            y[i, :] = self._step(t, y, i)
            self.ctx.update(y[i])

            # Handle monitors
            monitor_result = SolverMonitorState.aggregate(
                [monitor.evaluate() for monitor in self.monitors]
            )
            if monitor_result.code != ExecutionCode.CONTINUE:
                break

        # Handle termination
        self.ctx.end()
        sol = SolverSolution(t.copy(), y.copy())

        match monitor_result.code:
            case ExecutionCode.PASS:
                result = SolverResult(
                    ExecutionCode.PASS,
                    sol,
                    f"Solver converged successfully in {self.ctx.iteration} iterations",
                )
            case _:
                result = SolverResult(ExecutionCode.FAIL, sol, monitor_result.msg)
        logger.info("Solved.")

        for monitor in self.monitors:
            monitor.reset()

        return result

    def solve(self) -> SolverResult:
        """
        Solves the ODE using the initial conditions from self.params.y_0
        """
        if self.params is None:
            raise ValueError("Solver parameters have not been defined")

        y_0 = np.array([self.params.y_0], dtype=real_t)
        result = self.solve_from_partial(y_0)

        return result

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

    def _g(self, t: np_1D_real_arr, i: int) -> Callable: ...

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

        def root_finder_f(w: np_1D_real_arr):
            return w - self._beta(t, y, i - 1) - self.params.h * self._g(t, i - 1)(w)

        f = ODEVarFunction(self.params.f.dim, root_finder_f)

        if self.params.f.f_prime is not None:
            k = self.params.f.f_prime

            def root_finder_f_prime(t: real_t, w: np_1D_real_arr) -> np_2D_real_arr:
                return np.eye(self.params.f.dim) - self.params.h * k.eval(t, w)

            f_prime = Jacobian(self.params.f.dim, root_finder_f_prime)
            f.set_deriv(f_prime)

        self.root_finder.set_f(f)
        # self.root_finder.set_params(params)

        result = self.root_finder.solve(y[i - 1, :])
        return result.value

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

    def _g(self, t: np_1D_real_arr, i: int) -> Callable:
        def g(y: np_1D_real_arr):
            return self.params.f.eval(t[i] + self.params.h, y)

        return g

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

    def _beta(self, t: np_1D_real_arr, y: np_2D_real_arr, i: int) -> np_1D_real_arr:
        return y[i, :] + self.theta * self.params.h * self.params.f.eval(t[i], y[i, :])

    def _g(self, t: np_1D_real_arr, i: int) -> Callable:
        def g(y: np_1D_real_arr):
            return (1 - self.theta) * self.params.f.eval(t[i] + self.params.h, y)

        return g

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
