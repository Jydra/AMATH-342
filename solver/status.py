"""Control flow signalling and solver status definition

Classes:
    ControlFlowSignal: Enum defining control flow signals (e.g. CONTINUE, COMPLETE, ABORT)
    SolverStatus: Contains a ControlFlowSignal and status messages. Provides an interface for updating/aggregation
"""

from enum import IntEnum
from dataclasses import dataclass


class ControlFlowSignal(IntEnum):
    """
    == 0 : Continue
    > 0 : Stop
    max(list[ControlFlowSignal]) determines whether to stop
    """

    CONTINUE = 0
    COMPLETE = 1
    ABORT = 2

    @property
    def should_stop(self) -> bool:
        return bool(self.value)

    @property
    def has_error(self) -> bool:
        return int(self.value) >= 2


@dataclass
class SolverStatus:
    action: ControlFlowSignal = ControlFlowSignal.CONTINUE
    msg: str = ""

    @staticmethod
    def aggregate(results: list["SolverStatus"]):
        action = ControlFlowSignal(
            max(
                [result.action for result in results],
                default=ControlFlowSignal.CONTINUE,
            )
        )
        msgs = "\n".join([result.msg for result in results])
        return SolverStatus(action, msgs)

    def update(self, new_action: ControlFlowSignal, new_msg: str = "") -> None:
        self.action = max(self.action, new_action)

        if new_msg:
            self.add_msg(new_msg)

    def add_msg(self, new_msg: str) -> None:
        self.msg = "\n".join(filter(None, (self.msg, new_msg)))

    def clear(self):
        self.action = ControlFlowSignal.CONTINUE
        self.msg = ""

    @property
    def should_stop(self) -> bool:
        return self.action.should_stop

    @property
    def has_error(self) -> bool:
        return self.action.has_error
