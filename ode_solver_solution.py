from dataclasses import dataclass

from lib.ode_types import np_1D_real_arr, np_2D_real_arr


@dataclass(frozen=True)
class ODESolverSolution:
    t: np_1D_real_arr
    y: np_2D_real_arr


@dataclass(frozen=True)
class RootSolverSolution:
    w: np_1D_real_arr
