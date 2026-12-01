from dataclasses import dataclass
import numpy as np

from lib.solver.types import real_t, np_1D_real_arr, np_2D_real_arr
from lib.solver.solution import SolverSolution


class ODESolverSolution(SolverSolution):

    def __init__(self):
        self.idx = 0
        self.size = 0

    def initialize(self, x_0: np_2D_real_arr, num_iters: int = 128):
        self.x = np.pad(x_0, ((0, num_iters), (0, 0)))
        self.idx = len(x_0)

    def update(self, x: np_1D_real_arr, t=None):
        self.x[self.idx, :] = x[:]
        self.idx += 1

    @property
    def t(self):
        return self.x[:, 0]

    @property
    def y(self):
        return self.x[:, 1:]

    @property
    def current(self):
        return self.x[self.idx - 1, :]
