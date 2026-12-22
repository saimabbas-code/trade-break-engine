"""Read the paperwork without looking at the booking.

These functions take only the document text. If the reader knew the booked value it could "find" that value
in a messy document and confirm our own mistake, which is the same problem as look-ahead bias in a backtest.
"""
import re
from datetime import date, datetime

ALLOCATION_HEADER = "ALLOCATION LETTER"
_MONEY = r"\$?((?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2})(?!\d)"


def _first(pattern: str, text: str) -> str | None:
    m = re.search(pattern, text, re.MULTILINE)
    return m.group(1).strip() if m else None


def _cents(s: str | None) -> int | None:
    return None if s is None else int(s.replace(",", "").replace(".", ""))


def _date(s: str | None) -> date | None:
    if s is None:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        return None


def controlling_section(text: str) -> str:
    """Pick the document that sets the amount.

    A package can hold an allocation letter plus the executing broker's statement. The statement's total includes
    fees we did not agree to pay, so when a letter exists the letter controls and the statement is only evidence.
    """
    if ALLOCATION_HEADER in text:
        return text.split("--- ATTACHMENT ---")[0]
    return text


def extract(text: str) -> dict:
    doc = controlling_section(text)
    amount_label = "Allocated Amount" if ALLOCATION_HEADER in text else "Net Amount"
    return {
        "trade_ref": _first(r"^Trade Ref: (\S+)$", doc),
        "account": _first(r"^Account: (\S+)$", doc),
        "broker": _first(r"^Broker: (.+)$", doc),
        "amount_cents": _cents(_first(rf"^{amount_label}: {_MONEY}$", doc)),
        "trade_date": _date(_first(r"^Trade Date: (\S+)$", doc)),
    }
