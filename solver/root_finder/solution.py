from dataclasses import dataclass

from lib.solver.types import np_1D_real_arr
from lib.solver.solution import SolverSolution


@dataclass(frozen=True)
class RootSolverSolution(SolverSolution):
    w: np_1D_real_arr
