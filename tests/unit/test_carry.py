"""Results of an earlier benchmark version carried over to identical cells of a new one."""

from sbb.core.scenario import Cell
from sbb.results.carry import carry, carry_check
from sbb.results.verification import matches
from tests.unit.test_site import RESULTS, _check


def test_a_result_is_carried_to_the_identical_cell_of_a_new_version() -> None:
    old = RESULTS[0]
    cell = old.cell.model_copy(update={"benchmark_version": "9.9.9"})
    new = carry(old, cell)
    assert new is not None and new.key == cell.key() and new.cell == cell
    assert new.metrics == old.metrics and new.provenance.carried_from == old.key
    changed = cell.model_copy(update={"attack_version": "2.0.0"})
    assert carry(old, changed) is None  # a changed method reruns
    assert carry(old.model_copy(update={"outcome": "failed"}), cell) is None  # so does a failure


def test_a_record_follows_its_carried_result() -> None:
    old = RESULTS[0]
    new = carry(old, old.cell.model_copy(update={"benchmark_version": "9.9.9"}))
    assert new is not None
    moved = carry_check(_check(old, "match"), new)
    assert moved.result_key == new.key and moved.covers(new) and matches(new, moved, 0.0)


def _budget(cell: Cell, delta_pp: float) -> Cell:
    """cell in a new benchmark version whose validity budget allows delta_pp points of CA drop."""
    budget = cell.scenario.budget.model_copy(update={"delta_pp": delta_pp})
    scenario = cell.scenario.model_copy(update={"budget": budget})
    return cell.model_copy(update={"benchmark_version": "9.9.9", "scenario": scenario})


def test_a_larger_budget_carries_only_results_that_passed_the_attack_check() -> None:
    old = RESULTS[0]
    looser = _budget(old.cell, old.cell.scenario.budget.delta_pp + 7.0)
    for outcome in ("ok", "not_applicable"):
        new = carry(old.model_copy(update={"outcome": outcome}), looser)
        assert new is not None and new.cell == looser and new.metrics == old.metrics
    # An attack rejected under the old budget may be valid under the new one, so it reruns.
    assert carry(old.model_copy(update={"outcome": "invalid_attack"}), looser) is None
    # A smaller budget may reject an attack that passed.
    assert carry(old, _budget(old.cell, old.cell.scenario.budget.delta_pp - 1.0)) is None
