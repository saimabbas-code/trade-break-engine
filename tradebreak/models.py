"""Plain data types. Money is integer cents, so a one-cent difference is a real difference."""
from dataclasses import dataclass
from datetime import date
from enum import Enum


class Status(str, Enum):
    MATCH = "match"
    MISMATCH = "mismatch"
    UNVERIFIED = "unverified"      # could not be read. Never treated as a match or a mismatch.


class Action(str, Enum):
    APPROVE = "approve"
    RETURN = "return"
    REVIEW = "review"              # a person decides
    REREAD = "reread"              # pay for a slower, cleaner read, then decide


@dataclass(frozen=True)
class Booking:
    """What our own system says about the trade."""
    ticket_id: str
    trade_ref: str
    account: str
    broker: str
    amount_cents: int
    trade_date: date
    settle_date: date


@dataclass(frozen=True)
class Ticket:
    booking: Booking
    cheap_text: str                # fast read of the paperwork, noisy
    careful_text: str              # slow read of the same paperwork, mostly clean
    is_break: bool                 # ground truth. Used for fitting on past data and for scoring, never for deciding.
