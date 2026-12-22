import inspect
from dataclasses import replace
from datetime import date

import numpy as np

from tradebreak import extract as ex
from tradebreak.backtest import batch_signatures, run_once
from tradebreak.checks import compare, dup_key, is_duplicate, settles_on_time
from tradebreak.models import Action, Booking, Status
from tradebreak.policy import Costs, EVPolicy, RulePolicy, signature
from tradebreak.synth import World, make_batch

B = Booking("T1", "R73155204", "3518-06", "Broker Alpha LLC", 812_540, date(2026, 1, 9), date(2026, 1, 12))
DIRECT = "TRADE CONFIRMATION\nTrade Ref: R73155204\nAccount: 3518-06\nBroker: BROKER ALPHA, L.L.C.\nTrade Date: 2026-01-09\nNet Amount: $8,125.40"
LETTER = ("ALLOCATION LETTER\nTrade Ref: R73155204\nAccount: 3518-06\nBroker: Broker Alpha\nTrade Date: 2026-01-09\n"
          "Allocated Amount: $8,125.40\n--- ATTACHMENT ---\nBROKER STATEMENT\nTrade Ref: R73155204\nFees: $210.35\nNet Amount: $8,335.75")


def rule(booking, text, flag=False):
    return RulePolicy().decide(signature(compare(booking, ex.extract(text)), flag))


def test_clean_ticket_is_approved():
    assert rule(B, DIRECT) is Action.APPROVE


def test_letter_controls_over_the_larger_statement_total():
    assert ex.extract(LETTER)["amount_cents"] == 812_540
    assert rule(B, LETTER) is Action.APPROVE
    assert rule(replace(B, amount_cents=833_575), LETTER) is Action.RETURN


def test_swapped_digits_are_a_mismatch():
    assert compare(replace(B, account="3581-06"), ex.extract(DIRECT))["account"] is Status.MISMATCH


def test_unread_field_is_neither_match_nor_mismatch():
    text = DIRECT.replace("$8,125.40", "???")
    assert compare(B, ex.extract(text))["amount_cents"] is Status.UNVERIFIED
    assert rule(B, text) is Action.REVIEW


def test_confirmed_problem_outranks_open_question():
    text = DIRECT.replace("$8,125.40", "???")
    assert rule(replace(B, account="3581-06"), text) is Action.RETURN


def test_reader_cannot_see_the_booking():
    assert list(inspect.signature(ex.extract).parameters) == ["text"]


def test_ticket_is_not_its_own_duplicate():
    history = {dup_key(B): "T1"}
    assert not is_duplicate(B, history)
    assert is_duplicate(replace(B, ticket_id="T2"), history)


def test_friday_trade_settles_monday():
    assert settles_on_time(B)
    assert not settles_on_time(replace(B, settle_date=date(2026, 1, 13)))


def test_policy_fit_ignores_the_future():
    """Rewriting later batches must not change a policy fit on earlier ones."""
    rng = np.random.default_rng(0)
    s1, s2, y = batch_signatures(make_batch(600, date(2026, 1, 5), rng, World(), False, 0, []), {})
    before = EVPolicy(Costs()).fit(s1[:400], s2[:400], y[:400]).act1.copy()
    y[400:] = ~y[400:]
    assert (EVPolicy(Costs()).fit(s1[:400], s2[:400], y[:400]).act1 == before).all()


def test_reread_is_never_bought_when_it_costs_more_than_a_person():
    rng = np.random.default_rng(1)
    d = batch_signatures(make_batch(600, date(2026, 1, 5), rng, World(), False, 0, []), {})
    pol = EVPolicy(Costs(reread=30.0)).fit(*d)
    assert Action.REREAD not in {pol.decide(s) for s in range(18)}


def test_same_seed_same_answer():
    a, b = run_once(3, n_batches=5, batch=100), run_once(3, n_batches=5, batch=100)
    assert all((a[k] == b[k]).all() for k in a)
