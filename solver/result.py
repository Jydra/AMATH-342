from dataclasses import dataclass

from lib.solver.status import SolverStatus
from lib.solver.ode.solution import ODESolverSolution
from lib.solver.root_finder.solution import RootSolverSolution
from lib.solver.solution import SolverSolution


@dataclass
class SolverResult[T: SolverSolution]:
    solution: T
    status: SolverStatus


@dataclass
class ODESolverResult(SolverResult[ODESolverSolution]):
    pass


@dataclass
class RootSolverResult(SolverResult[RootSolverSolution]):
    pass
