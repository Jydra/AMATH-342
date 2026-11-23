from dataclasses import dataclass

from lib.ode_solver_monitor import ExecutionCode
from lib.ode_solver_solution import ODESolverSolution, RootSolverSolution


@dataclass
class ODESolverResult:
    code: ExecutionCode
    solution: ODESolverSolution
    msg: str


@dataclass
class RootSolverResult:
    code: ExecutionCode
    solution: RootSolverSolution
    msg: str
