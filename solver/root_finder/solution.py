from lib.solver.types import np_1D_real_arr
from lib.solver.solution import SolverSolution


class RootSolverSolution(SolverSolution):
    y: np_1D_real_arr

    def initialize(self, x_0: np_1D_real_arr):
        self.x = x_0.copy()

    def update(self, x: np_1D_real_arr):
        self.x = x.copy()

    @property
    def current(self) -> np_1D_real_arr:
        return self.x[:]
