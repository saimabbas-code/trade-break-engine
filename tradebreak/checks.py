"""Compare each field on its own, then run the date rule and the duplicate check."""
import re
from datetime import date, timedelta

from .models import Booking, Status

FIELDS = ("trade_ref", "account", "broker", "amount_cents", "trade_date")


def _norm_broker(s: str) -> str:
    s = re.sub(r"[.,]", "", s).upper()
    return re.sub(r"\s+(LLC|LP|INC)$", "", re.sub(r"\s+", " ", s).strip())


def compare(booking: Booking, support: dict) -> dict[str, Status]:
    """Identifiers must match exactly. 3518 is not 3581, so there is no fuzzy matching on them."""
    out = {}
    for f in FIELDS:
        ours, theirs = getattr(booking, f), support[f]
        if theirs is None:
            out[f] = Status.UNVERIFIED
        elif f == "broker":
            out[f] = Status.MATCH if _norm_broker(ours) == _norm_broker(theirs) else Status.MISMATCH
        else:
            out[f] = Status.MATCH if ours == theirs else Status.MISMATCH
    return out


def next_business_day(d: date) -> date:
    d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def settles_on_time(b: Booking) -> bool:
    """T+1 on weekdays. Exchange holidays are left out."""
    return b.settle_date == next_business_day(b.trade_date)


def is_duplicate(b: Booking, history: dict[tuple, str]) -> bool:
    """True when an earlier ticket has the same reference, account, broker and amount.

    `history` maps that key to the ticket that first used it. A ticket never counts as a duplicate of itself.
    """
    first = history.get(dup_key(b))
    return first is not None and first != b.ticket_id


def dup_key(b: Booking) -> tuple:
    return (b.trade_ref, b.account, _norm_broker(b.broker), b.amount_cents)
