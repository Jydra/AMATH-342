import numpy as np
from abc import ABC, abstractmethod

from lib.solver.types import np_1D_real_arr


class SolverSolution(ABC):
    @abstractmethod
    def initialize(self, x_0): ...

    @abstractmethod
    def update(self, x: np_1D_real_arr): ...

    @property
    @abstractmethod
    def current(self) -> np_1D_real_arr: ...
