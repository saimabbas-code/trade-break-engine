"""Walk forward through time: fit on earlier batches, decide on the next one, never the other way round."""
from datetime import date, timedelta

import numpy as np

from .checks import compare, dup_key, is_duplicate, settles_on_time
from .extract import extract
from .models import Action
from .policy import Costs, EVPolicy, RulePolicy, signature
from .synth import World, make_batch

POLICIES = ("approve_all", "rules_cheap_read", "rules_careful_read", "ev_frozen", "ev_walk_forward")


def batch_signatures(tickets, history):
    """Evidence for each ticket under both reads. Adds tickets to `history` only after they have been checked."""
    s1, s2, y = [], [], []
    for t in tickets:
        flag = (not settles_on_time(t.booking)) or is_duplicate(t.booking, history)
        s1.append(signature(compare(t.booking, extract(t.cheap_text)), flag))
        s2.append(signature(compare(t.booking, extract(t.careful_text)), flag))
        y.append(t.is_break)
        history.setdefault(dup_key(t.booking), t.booking.ticket_id)
    return np.array(s1), np.array(s2), np.array(y)


def score(action: Action, is_break: bool, c: Costs) -> float:
    if action is Action.APPROVE:
        return c.missed_break if is_break else 0.0
    if action is Action.RETURN:
        return 0.0 if is_break else c.false_return
    return c.review


def run_once(seed: int, costs=Costs(), world=World(), n_batches=12, batch=400, warmup=3, shift_at=7, window=3):
    """One simulated history. Returns per-policy cost, misses and false returns per ticket after the warm-up."""
    rng = np.random.default_rng(seed)
    history, past, data = {}, [], []
    for b in range(n_batches):
        start = date(2026, 1, 5) + timedelta(weeks=b)
        tickets = make_batch(batch, start, rng, world, b >= shift_at, b * batch, past)
        data.append(batch_signatures(tickets, history))

    rules = RulePolicy()
    fit = lambda parts: EVPolicy(costs).fit(*(np.concatenate(x) for x in zip(*parts)))
    frozen = fit(data[:warmup])
    tot = {p: np.zeros(4) for p in POLICIES}            # cost, missed breaks, false returns, human reviews
    n = 0
    for b in range(warmup, n_batches):
        live = fit(data[max(0, b - window):b])          # strictly earlier batches
        for s1, s2, y in zip(*data[b]):
            n += 1
            picks = {"approve_all": (Action.APPROVE, 0.0),
                     "rules_cheap_read": (rules.decide(s1), 0.0),
                     "rules_careful_read": (rules.decide(s2), costs.reread)}
            for name, pol in (("ev_frozen", frozen), ("ev_walk_forward", live)):
                act = pol.decide(s1)
                picks[name] = (pol.decide_after_reread(s2), costs.reread) if act is Action.REREAD else (act, 0.0)
            for name, (act, extra) in picks.items():
                tot[name] += (score(act, y, costs) + extra, act is Action.APPROVE and y,
                              act is Action.RETURN and not y, act is Action.REVIEW)
    return {p: v / n for p, v in tot.items()}


def monte_carlo(seeds: int, **kw):
    runs = [run_once(s, **kw) for s in range(seeds)]
    return {p: np.array([r[p] for r in runs]) for p in POLICIES}


def mean_ci(x: np.ndarray) -> tuple[float, float]:
    """Mean and the half-width of a normal 95% interval across simulated histories."""
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))
