"""Two ways to turn check results into an action.

RulePolicy is the plain version: any mismatch is a return, anything unread goes to a person, the rest is approved.
EVPolicy asks what each action is expected to cost and also prices a fourth choice, paying for a better read first.
"""
from dataclasses import dataclass

import numpy as np

from .models import Action, Status

N_SIG = 18      # 3 mismatch buckets x 3 unread buckets x 2 for the hard flags


@dataclass(frozen=True)
class Costs:
    """Dollars per ticket. These are assumptions, not data. Change them and the policy changes with them."""
    missed_break: float = 400.0     # approving a bad trade
    false_return: float = 40.0      # sending back a good one
    review: float = 25.0            # a person's time
    reread: float = 2.0             # the slower read


def signature(status: dict[str, Status], hard_flag: bool) -> int:
    """Squeeze one ticket's evidence into a number from 0 to 17."""
    vals = list(status.values())
    mism = min(vals.count(Status.MISMATCH), 2)
    unread = min(vals.count(Status.UNVERIFIED), 2)
    return mism * 6 + unread * 2 + int(hard_flag)


def unpack(sig: int) -> tuple[int, int, int]:
    return sig // 6, (sig % 6) // 2, sig % 2


class RulePolicy:
    def decide(self, sig: int) -> Action:
        mism, unread, flag = unpack(sig)
        if mism or flag:
            return Action.RETURN          # a confirmed problem outranks an open question
        return Action.REVIEW if unread else Action.APPROVE


class EVPolicy:
    """Two-stage decision under uncertainty, fit on past tickets only."""

    def __init__(self, costs: Costs, smoothing: float = 0.5):
        self.costs, self.a = costs, smoothing

    def fit(self, sig1: np.ndarray, sig2: np.ndarray, is_break: np.ndarray) -> "EVPolicy":
        c, a = self.costs, self.a
        joint = np.zeros((2, N_SIG, N_SIG))                     # counts[class, cheap read, careful read]
        np.add.at(joint, (is_break.astype(int), sig1, sig2), 1)

        # Careful read in hand: P(break | sig2), then the cheapest final action.
        by2 = joint.sum(axis=1) + a / N_SIG
        self.p2 = by2[1] / by2.sum(axis=0)
        self.final_cost2, self.final_act2 = self._best_final(self.p2)

        # Only the cheap read in hand: act now, or pay for the careful read.
        by1 = joint.sum(axis=2) + a / N_SIG
        self.p1 = by1[1] / by1.sum(axis=0)
        now_cost, now_act = self._best_final(self.p1)
        trans = joint.sum(axis=0) + a / N_SIG
        trans /= trans.sum(axis=1, keepdims=True)               # P(sig2 | sig1)
        reread_cost = c.reread + trans @ self.final_cost2
        self.value_of_reread = now_cost - reread_cost
        self.act1 = np.where(self.value_of_reread > 0, 3, now_act)
        return self

    def _best_final(self, p: np.ndarray):
        c = self.costs
        table = np.stack([p * c.missed_break, (1 - p) * c.false_return, np.full_like(p, c.review)])
        return table.min(axis=0), table.argmin(axis=0)

    ACTIONS = (Action.APPROVE, Action.RETURN, Action.REVIEW, Action.REREAD)

    def decide(self, sig1: int) -> Action:
        return self.ACTIONS[self.act1[sig1]]

    def decide_after_reread(self, sig2: int) -> Action:
        return self.ACTIONS[self.final_act2[sig2]]
