from abc import ABC
import numpy as np
from typing import Callable
import logging

from lib.solver.types import real_t, scalar_t, np_1D_real_arr, np_2D_real_arr
from lib.solver.ode.params import ODESolverParams
from lib.solver.function import ODELinearFunction, ODEVarFunction, Jacobian
from lib.solver.root_finder.solver import RootFinder
from lib.solver.ode.solution import ODESolverSolution
from lib.solver.result import ODESolverResult
from lib.solver.status import ControlFlowSignal, SolverStatus
from lib.solver.solver import Solver

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)


class ODESolver(Solver):
    """
    Solves equations of the form y' = f(t, y(t)) by advancing forward from t_0 to
    t_0 + t_star in increments of h.

    Fields:
        is_explicit: bool
        order: int
        params: ODESolverParams
    """

    solution_cls = ODESolverSolution
    result_cls = ODESolverResult

    def __init__(self, is_explicit: bool, order: int):
        super().__init__()
        self.is_explicit = is_explicit
        self.order = order

        if self.is_explicit:
            self._step = self._step_explicit
        else:
            self._step = self._step_implicit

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

    def solve_from_partial(self, y_i: np_2D_real_arr) -> ODESolverResult:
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
        N = self.params.num_steps  # total number of steps, incl. y_i

        # TODO: Move into SolverSolution
        # y = np.zeros((N, self.params.dim_y), dtype=real_t)
        # y[:len_yi, :] = y_i[:, :]
        # t = np.zeros(N)
        # t[:len_yi] = [self.params.h * i for i in range(len_yi)]

        # monitor_result = SolverStatus()  # for the linter

        # constant timestep
        t_0 = np.array([self.params.h * i for i in range(len_yi)]) + self.params.t_0
        x_0 = np.hstack((t_0[:, np.newaxis], y_i))

        self.ctx.reset()
        self.ctx.set(y_i[-1])
        self.solution.initialize(x_0, N - len_yi + 1)
        self.ctx.start()

        # Iteration loop
        for i in range(len_yi, N + 1):
            t = self.solution.t
            y = self.solution.y
            t_curr = self.params.t_0 + self.params.h * i
            y_curr = self._step(t, y, i)
            x_curr = np.concatenate(([t_curr], y_curr))

            self.solution.update(x_curr)
            self.ctx.update(y[i])

            # Handle monitors
            if self.ctx.status.should_stop:
                break

        # Handle termination
        result = self.handle_monitor_result(self.ctx.status)
        self.ctx.end()
        logger.info("Solved.")

        return result

    def solve(self) -> ODESolverResult:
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

    def _g(
        self, t: np_1D_real_arr, i: int
    ) -> Callable[[np_1D_real_arr], np_1D_real_arr]: ...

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
        return result.solution.x

    def _step_implicit_linear(
        self, t: np_1D_real_arr, y: np_2D_real_arr, i: int, f: ODELinearFunction
    ) -> np_1D_real_arr:
        """Linear version of _step_implicit()"""
        raise NotImplementedError("Implicit linear step not implemented")

    def handle_monitor_result(self, status: SolverStatus) -> ODESolverResult:
        result = ODESolverResult(self.solution, status)
        match result.status.action:
            case ControlFlowSignal.COMPLETE:
                msg = (
                    f"Solver converged successfully in {self.ctx.iteration} iterations"
                )
                result.status.add_msg(msg)
            case _:
                pass
        return result

    # def is_stable()

    # Calculate I + h\lambda A for linear problems?
