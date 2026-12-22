"""Made-up trades with known errors, so every decision can be scored. All names and numbers are invented."""
from dataclasses import dataclass, replace
from datetime import date, timedelta

import numpy as np

from .checks import next_business_day
from .models import Booking, Ticket

BROKERS = ("Broker Alpha LLC", "Broker Bravo LP", "Broker Charlie Inc", "Broker Delta LLC")


@dataclass(frozen=True)
class World:
    break_rate: float = 0.08
    allocation_share: float = 0.25
    cheap_noise: float = 0.05        # chance the fast read damages a given field
    careful_noise: float = 0.004
    noise_after_shift: float = 0.15  # a new document layout arrives and the fast read gets worse


def _money(c: int) -> str:
    return f"${c // 100:,}.{c % 100:02d}"


def _swap_digits(s: str, rng) -> str:
    """Swap two neighbouring digits that differ, the classic typing error."""
    spots = [i for i in range(len(s) - 1) if s[i].isdigit() and s[i + 1].isdigit() and s[i] != s[i + 1]]
    if not spots:
        return s
    i = spots[rng.integers(len(spots))]
    return s[:i] + s[i + 1] + s[i] + s[i + 2:]


def _damage(text: str, p: float, rng) -> str:
    out = []
    for line in text.split("\n"):
        if ": " in line and rng.random() < p:
            if rng.random() < 0.6:
                line = line.split(": ")[0] + ": ???"            # unreadable
            else:
                label, val = line.split(": ", 1)
                line = f"{label}: {_swap_digits(val, rng)}"     # readable and wrong, the harder case
        out.append(line)
    return "\n".join(out)


def _paperwork(b: Booking, allocation: bool, fees: int) -> str:
    head = f"Trade Ref: {b.trade_ref}\nAccount: {b.account}\nBroker: {b.broker}\nTrade Date: {b.trade_date}"
    if not allocation:
        return f"TRADE CONFIRMATION\n{head}\nNet Amount: {_money(b.amount_cents)}"
    return (f"ALLOCATION LETTER\n{head}\nAllocated Amount: {_money(b.amount_cents)}\n--- ATTACHMENT ---\n"
            f"BROKER STATEMENT\nTrade Ref: {b.trade_ref}\nFees: {_money(fees)}\nNet Amount: {_money(b.amount_cents + fees)}")


def make_batch(n: int, start: date, rng, world: World, shifted: bool, first_id: int, past: list[Booking]) -> list[Ticket]:
    """`past` is the running list of earlier true bookings. Duplicates are drawn from it."""
    noise = world.noise_after_shift if shifted else world.cheap_noise
    out = []
    for k in range(n):
        td = start + timedelta(days=int(rng.integers(0, 5)))
        while td.weekday() >= 5:
            td += timedelta(days=1)
        true = Booking(f"T{first_id + k:07d}", f"R{rng.integers(10**7, 10**8)}", f"{rng.integers(0, 10**4):04d}-{rng.integers(0, 100):02d}",
                       BROKERS[rng.integers(len(BROKERS))], int(rng.integers(5_000, 50_000_000)), td, next_business_day(td))
        allocation, fees = rng.random() < world.allocation_share, int(rng.integers(100, 50_000))
        doc, booked, broken = _paperwork(true, allocation, fees), true, False
        if rng.random() < world.break_rate:
            broken = True
            kind = rng.choice(["amount", "ref", "account", "date", "settle", "fee_total", "duplicate"])
            if kind == "fee_total" and not allocation:
                kind = "amount"
            if kind == "duplicate" and not past:
                kind = "amount"
            if kind == "amount":
                booked = replace(true, amount_cents=true.amount_cents + int(rng.integers(1, 100_000)))
            elif kind == "ref":
                booked = replace(true, trade_ref=_swap_digits(true.trade_ref, rng))
                broken = booked != true
            elif kind == "account":
                booked = replace(true, account=_swap_digits(true.account, rng))
                broken = booked != true
            elif kind == "date":
                d = next_business_day(td)
                booked = replace(true, trade_date=d, settle_date=next_business_day(d))
            elif kind == "settle":
                booked = replace(true, settle_date=next_business_day(true.settle_date))
            elif kind == "fee_total":
                booked = replace(true, amount_cents=true.amount_cents + fees)       # booked off the wrong document
            else:
                old = past[rng.integers(len(past))]
                booked = replace(old, ticket_id=true.ticket_id)
                doc = _paperwork(booked, False, 0)
        if not broken:
            past.append(booked)
        out.append(Ticket(booked, _damage(doc, noise, rng), _damage(doc, world.careful_noise, rng), broken))
    return out
