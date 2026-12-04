"""PricingFleet.price_vessel: one vessel, reduced costs supplied by the caller."""

import math
import threading

import numpy as np
import pytest

import celerisroute as cr
from test_fleet import make_case


def vessel_paths(case, v, extra_forbidden=()):
    removed = set(extra_forbidden)
    return [path for path in case.paths(v) if removed.isdisjoint(path)]


def own_cost(case, v, path, reduced):
    """Reduced cost of a path under caller-supplied edge costs plus the vessel's offsets."""
    return sum(float(reduced[e]) + case.offsets[v].get(e, 0.0) for e in path)


def fixed_part(case, v, duals, exclude_fixed):
    if exclude_fixed:
        return 0.0
    return float(case.fixed_cost[v]) - sum(duals[row] * value for row, value in case.fixed[v].items())


def expected(case, v, reduced, algorithm, extra_forbidden=(), duals=None, exclude_fixed=False):
    """(status, sorted reduced costs of the admissible paths, paths in that order)."""
    duals = np.zeros(case.matrix.shape[0]) if duals is None else duals
    paths = vessel_paths(case, v, extra_forbidden)
    if not paths:
        return "unreachable", [], []
    if algorithm == "rcsp":
        paths = [path for path in paths if case.feasible(v, path)]
        if not paths:
            return "infeasible", [], []
    fixed = fixed_part(case, v, duals, exclude_fixed)
    scored = sorted((fixed + own_cost(case, v, path, reduced), path) for path in paths)
    return "optimal", [cost for cost, _ in scored], [path for _, path in scored]


@pytest.mark.parametrize("algorithm", ["rcsp", "dag"])
@pytest.mark.parametrize("seed", range(8))
def test_matches_brute_force(seed, algorithm):
    case = make_case(seed, num_vessels=10)
    fleet = case.fleet(algorithm)
    rng = np.random.default_rng(1000 + seed)
    num_edges = case.instance.num_edges
    # Before any dual update the fixed coefficients are priced at zero, after
    # one with the fleet's duals; exclude_fixed leaves the fixed terms out.
    for with_duals, exclude_fixed in ((False, False), (True, False), (True, True)):
        if with_duals:
            fleet.update_duals(case.duals)
        duals = case.duals if with_duals else None
        for v in range(case.num_vessels):
            reduced = rng.integers(-6, 7, size=num_edges).astype(np.float64)
            extra = rng.choice(num_edges, size=int(rng.integers(0, 4)), replace=False).tolist()
            result = fleet.price_vessel(v, reduced, extra, negative_only=False,
                                        exclude_fixed=exclude_fixed)
            status, costs, paths = expected(case, v, reduced, algorithm, extra, duals,
                                            exclude_fixed)
            assert result.status == status, (v, exclude_fixed)
            assert result.exact
            if status != "optimal":
                assert result.best_reduced_cost == math.inf
                assert result.lower_bound == math.inf
                assert len(result) == 0
                continue
            assert result.best_reduced_cost == pytest.approx(costs[0])
            assert result.lower_bound == result.best_reduced_cost
            assert len(result) == 1
            column = result[0]
            assert column.vessel == f"v{v}" and column.vessel_index == v
            assert column.reduced_cost == pytest.approx(costs[0])
            edges = column.edges.tolist()
            assert edges in [p for c, p in zip(costs, paths) if c == pytest.approx(costs[0])]
            assert not set(edges) & set(extra)
            original, _, coefficients = case.evaluate(v, edges)
            if exclude_fixed:
                original -= float(case.fixed_cost[v])
                for row, value in case.fixed[v].items():
                    coefficients[row] -= value
            assert column.original_cost == pytest.approx(original)
            np.testing.assert_allclose(column.dense_coefficients(), coefficients, atol=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_k_best_on_a_dag(seed):
    case = make_case(seed, num_vessels=8)
    fleet = case.fleet("dag")
    rng = np.random.default_rng(seed)
    for v in range(case.num_vessels):
        reduced = rng.integers(-6, 7, size=case.instance.num_edges).astype(np.float64)
        result = fleet.price_vessel(v, reduced, max_paths=4, negative_only=False)
        status, costs, _ = expected(case, v, reduced, "dag")
        assert result.status == status
        assert [column.reduced_cost for column in result] == pytest.approx(costs[:4])


def test_negative_only_filters_columns():
    case = make_case(3, num_vessels=10)
    fleet = case.fleet("rcsp")
    reduced = np.full(case.instance.num_edges, 5.0)  # every path costs something
    for v in range(case.num_vessels):
        result = fleet.price_vessel(v, reduced, exclude_fixed=True)
        assert len(result) == 0
        if result.status == "optimal":
            assert result.best_reduced_cost >= 0 and result.exact


@pytest.mark.parametrize("seed", range(4))
def test_interrupted_search_keeps_a_valid_lower_bound(seed):
    case = make_case(seed, num_vessels=10)
    fleet = case.fleet("rcsp")
    rng = np.random.default_rng(seed)
    for v in range(case.num_vessels):
        reduced = rng.integers(-6, 7, size=case.instance.num_edges).astype(np.float64)
        result = fleet.price_vessel(v, reduced, time_limit=0.0, negative_only=False)
        status, costs, _ = expected(case, v, reduced, "rcsp")
        if status == "unreachable":
            # No path at all: proven by the relaxation, whatever the search did.
            assert result.status == "unreachable" and result.exact
            continue
        assert result.status == "interrupted"
        assert not result.exact
        assert math.isnan(result.best_reduced_cost)
        assert len(result) == 0
        true_minimum = costs[0] if costs else math.inf
        assert result.lower_bound <= true_minimum
        # The bound is the resource-relaxed minimum.
        relaxed = min(fixed_part(case, v, np.zeros(7), False) + own_cost(case, v, path, reduced)
                      for path in vessel_paths(case, v))
        assert result.lower_bound == pytest.approx(relaxed)


def test_heuristic_search_is_never_called_exact():
    case = make_case(5, num_vessels=10)
    fleet = case.fleet("rcsp", dominance_tolerance=0.5)
    rng = np.random.default_rng(5)
    for v in range(case.num_vessels):
        reduced = rng.integers(-6, 7, size=case.instance.num_edges).astype(np.float64)
        result = fleet.price_vessel(v, reduced, negative_only=False)
        status, costs, _ = expected(case, v, reduced, "rcsp")
        if status == "unreachable":
            assert result.status == "unreachable"
            continue
        assert not result.exact
        true_minimum = costs[0] if costs else math.inf
        assert result.lower_bound <= true_minimum
        if result.status == "optimal":
            assert result.lower_bound <= result.best_reduced_cost
            assert result.best_reduced_cost >= true_minimum - 1e-9


def test_concurrent_calls_match_sequential_ones():
    case = make_case(7, num_vessels=16)
    fleet = case.fleet("rcsp")
    rng = np.random.default_rng(7)
    costs = [rng.integers(-6, 7, size=case.instance.num_edges).astype(np.float64)
             for _ in range(case.num_vessels)]
    sequential = [fleet.price_vessel(v, costs[v], negative_only=False)
                  for v in range(case.num_vessels)]
    parallel = [None] * case.num_vessels

    def work(v):
        for _ in range(20):
            parallel[v] = fleet.price_vessel(v, costs[v], negative_only=False)

    threads = [threading.Thread(target=work, args=(v,)) for v in range(case.num_vessels)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for a, b in zip(sequential, parallel):
        assert a.status == b.status
        assert a.best_reduced_cost == b.best_reduced_cost or (
            math.isinf(a.best_reduced_cost) and math.isinf(b.best_reduced_cost))
        assert [c.edges.tolist() for c in a] == [c.edges.tolist() for c in b]


def test_shared_reduced_costs_reproduce_the_fleet():
    """With the fleet's own reduced costs and no vessel coefficients, one vessel
    priced alone is the fleet's answer for that vessel."""
    case = make_case(2, num_vessels=12)
    for v in range(case.num_vessels):
        case.coefficients[v] = None
    fleet = case.fleet("rcsp")
    whole = fleet.price(case.duals, negative_only=False)
    reduced = case.network.edge_cost - case.matrix.T @ case.duals
    for v in range(case.num_vessels):
        alone = fleet.price_vessel(v, reduced, negative_only=False)
        assert alone.status == whole.statuses[v]
        assert alone.best_reduced_cost == pytest.approx(whole.best_reduced_costs[v])


def test_rejects_bad_arguments():
    case = make_case(1, num_vessels=3)
    fleet = case.fleet("rcsp")
    num_edges = case.instance.num_edges
    good = np.zeros(num_edges)
    with pytest.raises(ValueError):
        fleet.price_vessel(0, good[:-1])
    with pytest.raises(ValueError):
        fleet.price_vessel(0, np.full(num_edges, np.nan))
    with pytest.raises(ValueError):
        fleet.price_vessel(0, np.full(num_edges, -np.inf))
    with pytest.raises(IndexError):
        fleet.price_vessel(3, good)
    with pytest.raises(ValueError):
        fleet.price_vessel(0, good, [num_edges])
    with pytest.raises(TypeError):
        fleet.price_vessel(0, good, [0.5])
    with pytest.raises(NotImplementedError):
        fleet.price_vessel(0, good, max_paths=2)
    with pytest.raises(ValueError):
        fleet.price_vessel(0, good, time_limit=-1.0)
    assert isinstance(fleet.price_vessel(0, good), cr.VesselPriceResult)
