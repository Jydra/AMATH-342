from dataclasses import dataclass

from lib.solver.types import np_1D_real_arr, np_2D_real_arr
from lib.solver.solution import SolverSolution


@dataclass(frozen=True)
class ODESolverSolution(SolverSolution):
    t: np_1D_real_arr
    y: np_2D_real_arr
