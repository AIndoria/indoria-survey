"""Exact deterministic roster selection (revision 9). Metadata only: no pixels, catalogs, truth or candidates.

Input: candidate windows already in canonical priority order (seeded hash rank). Each item is described only by
``(field, night, stratum, cell)``: observing field, Palomar night key, Galactic stratum index and secondary
seeing/depth/cadence cell.

Selected roster, defined mathematically (independent of any solver's internal choices):

1. HARD constraints: exactly ``quotas[g]`` windows in every stratum ``g``; at most ``field_cap`` windows per field; at
   most ``night_cap`` windows per night.
2. Among all rosters satisfying (1), only those covering the MAXIMUM number ``D`` of distinct (stratum, cell) pairs
   remain (secondary diversity: a preference that can never cost quota feasibility).
3. Among those, the roster whose ascending list of priority ranks is lexicographically smallest.

Method: ``D`` is one integer programme; (3) is built by walking the priority order and keeping an item iff a completion
satisfying (1) and (2) still exists (an exact yes/no integer programme; HiGHS via ``scipy.optimize.milp``). Every
feasible answer is verified independently in plain Python. The solver only ever answers feasibility or the unique
optimum value, so the roster does not depend on which of several solutions it happens to return.

Failure is never reported as infeasibility: any solver status other than "optimal" or "infeasible", any witness that does
not verify, and any contradiction between formulations raises ``SelectorFailure``. Scientific infeasibility is declared
only when the exact-quota programme is infeasible AND the separate maximum-cardinality programme certifies that fewer
than ``sum(quotas)`` windows can be chosen under the quota caps.
"""

from __future__ import annotations

from collections import Counter
from typing import NamedTuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

METHOD_ID = "indoria-exact-roster-lexfirst-v1"
SOLVE_TIME_LIMIT_SECONDS = 600.0  # a host protection only: exceeding it is a SelectorFailure, never a different roster
_OPTIMAL, _INFEASIBLE = 0, 2  # scipy.optimize.milp status codes


class SelectorFailure(RuntimeError):
    """The optimiser could not certify an answer. Not a scientific selection shortfall."""


class Item(NamedTuple):
    field: str
    night: str
    stratum: int
    cell: tuple


def _solve(objective, rows, lower, upper, n) -> tuple[int, np.ndarray | None]:
    """Binary programme ``min objective.x`` subject to ``lower <= A x <= upper``; ``rows`` are {column: coefficient}."""
    data, indices, indptr = [], [], [0]
    for row in rows:
        for col, value in row.items():
            indices.append(col)
            data.append(value)
        indptr.append(len(indices))
    matrix = csr_matrix((data, indices, indptr), shape=(len(rows), n), dtype=float)
    try:
        res = milp(np.asarray(objective, float), constraints=LinearConstraint(matrix, np.asarray(lower, float), np.asarray(upper, float)),
                   integrality=np.ones(n), bounds=Bounds(np.zeros(n), np.ones(n)),
                   options={"time_limit": SOLVE_TIME_LIMIT_SECONDS, "mip_rel_gap": 0.0, "presolve": True})
    except Exception as exc:
        raise SelectorFailure(f"integer-programme solver raised {type(exc).__name__}: {exc}") from exc
    if res.status == _INFEASIBLE:
        return _INFEASIBLE, None
    if res.status != _OPTIMAL or res.x is None:
        raise SelectorFailure(f"integer-programme solver did not certify a result (status {res.status}: {res.message})")
    x = np.asarray(res.x, float)
    if np.any(np.abs(x - np.round(x)) > 1e-6):
        raise SelectorFailure("integer-programme solver returned a non-integral solution")
    return _OPTIMAL, np.round(x).astype(int)


class _Problem:
    def __init__(self, items: list[Item], quotas: tuple[int, ...], field_cap: int, night_cap: int):
        self.items, self.quotas, self.field_cap, self.night_cap = items, tuple(quotas), field_cap, night_cap

    def open_items(self, forced: list[int], start: int) -> list[int]:
        """Items from ``start`` on that could still join ``forced``; interchangeable items keep their best-ranked one."""
        fields = Counter(self.items[i].field for i in forced)
        nights = Counter(self.items[i].night for i in forced)
        strata = Counter(self.items[i].stratum for i in forced)
        seen, out = set(), []
        for i in range(start, len(self.items)):
            it = self.items[i]
            if fields[it.field] >= self.field_cap or nights[it.night] >= self.night_cap or strata[it.stratum] >= self.quotas[it.stratum]:
                continue
            if self.field_cap == 1 and self.night_cap == 1:  # at most one of an identical group can ever be chosen
                if it in seen:
                    continue
                seen.add(it)
            out.append(i)
        return out

    def compatible(self, forced: list[int], i: int) -> bool:
        """Item ``i`` can join ``forced`` without breaking a cap or exceeding its stratum quota."""
        it = self.items[i]
        return (sum(self.items[j].field == it.field for j in forced) < self.field_cap
                and sum(self.items[j].night == it.night for j in forced) < self.night_cap
                and sum(self.items[j].stratum == it.stratum for j in forced) < self.quotas[it.stratum])

    def _base_rows(self, forced, open_, exact: bool):
        fields = Counter(self.items[i].field for i in forced)
        nights = Counter(self.items[i].night for i in forced)
        strata = Counter(self.items[i].stratum for i in forced)
        groups: dict[tuple, list[int]] = {}
        for col, i in enumerate(open_):
            it = self.items[i]
            groups.setdefault(("field", it.field), []).append(col)
            groups.setdefault(("night", it.night), []).append(col)
        rows, lower, upper = [], [], []
        for (kind, key), cols in sorted(groups.items()):
            cap = self.field_cap - fields[key] if kind == "field" else self.night_cap - nights[key]
            rows.append({c: 1.0 for c in cols})
            lower.append(0.0)
            upper.append(float(cap))
        for g, quota in enumerate(self.quotas):
            need = quota - strata[g]
            cols = {c: 1.0 for c, i in enumerate(open_) if self.items[i].stratum == g}
            if exact and need > len(cols):
                return None
            if cols:
                rows.append(cols)
                lower.append(float(need) if exact else 0.0)
                upper.append(float(need))
        return rows, lower, upper

    def _cells(self, forced, open_):
        covered = {(self.items[i].stratum, self.items[i].cell) for i in forced}
        free: dict[tuple, list[int]] = {}
        for col, i in enumerate(open_):
            key = (self.items[i].stratum, self.items[i].cell)
            if key not in covered:
                free.setdefault(key, []).append(col)
        return len(covered), [free[k] for k in sorted(free)]

    def verify(self, chosen: list[int], *, exact: bool = True) -> None:
        its = [self.items[i] for i in chosen]
        strata = Counter(i.stratum for i in its)
        ok = (len(set(chosen)) == len(chosen)
              and max(Counter(i.field for i in its).values(), default=0) <= self.field_cap
              and max(Counter(i.night for i in its).values(), default=0) <= self.night_cap
              and all((strata[g] == q if exact else strata[g] <= q) for g, q in enumerate(self.quotas)))
        if not ok:
            raise SelectorFailure("the solver's witness violates a hard selection constraint")

    def completion(self, forced: list[int], start: int, min_cells: int) -> list[int] | None:
        """A full roster extending ``forced`` with items from ``start`` on that covers >= ``min_cells`` cells, or None."""
        if len(forced) == sum(self.quotas):
            covered = len({(self.items[i].stratum, self.items[i].cell) for i in forced})
            return list(forced) if covered >= min_cells else None
        open_ = self.open_items(forced, start)
        base = self._base_rows(forced, open_, True)
        if base is None or not open_:
            return None
        rows, lower, upper = base
        covered, free = self._cells(forced, open_)
        need = min_cells - covered
        if need > len(free):
            return None
        n = len(open_)
        if need > 0:
            for k, cols in enumerate(free):  # y_k <= sum of x in cell k
                rows.append({n + k: 1.0, **{c: -1.0 for c in cols}})
                lower.append(-float(len(cols)))
                upper.append(0.0)
            rows.append({n + k: 1.0 for k in range(len(free))})
            lower.append(float(need))
            upper.append(float(len(free)))
            n += len(free)
        status, x = _solve(np.zeros(n), rows, lower, upper, n)
        if status == _INFEASIBLE:
            return None
        full = list(forced) + [i for col, i in enumerate(open_) if x[col]]
        self.verify(full)
        if len({(self.items[i].stratum, self.items[i].cell) for i in full}) < min_cells:
            raise SelectorFailure("the solver's witness does not reach the required cell coverage")
        return full

    def max_diversity(self) -> tuple[int, list[int]] | None:
        """(D, a witness) over exact-quota rosters, or None if no roster satisfies the hard constraints."""
        open_ = self.open_items([], 0)
        base = self._base_rows([], open_, True)
        if base is None or not open_:
            return None
        rows, lower, upper = base
        _, free = self._cells([], open_)
        n = len(open_)
        for k, cols in enumerate(free):
            rows.append({n + k: 1.0, **{c: -1.0 for c in cols}})
            lower.append(-float(len(cols)))
            upper.append(0.0)
        objective = np.concatenate([np.zeros(n), -np.ones(len(free))])
        status, x = _solve(objective, rows, lower, upper, n + len(free))
        if status == _INFEASIBLE:
            return None
        chosen = [i for col, i in enumerate(open_) if x[col]]
        self.verify(chosen)
        d = int(sum(x[n:]))
        if len({(self.items[i].stratum, self.items[i].cell) for i in chosen}) < d:
            raise SelectorFailure("the solver's diversity optimum does not verify")
        return d, chosen

    def max_cardinality(self, strata: tuple[int, ...] | None = None, capped: bool = True) -> int:
        """Largest number of windows selectable under field/night caps (and quota caps if ``capped``) within ``strata``."""
        allowed = set(range(len(self.quotas))) if strata is None else set(strata)
        quotas = tuple((q if capped else len(self.items)) if g in allowed else 0 for g, q in enumerate(self.quotas))
        sub = _Problem(self.items, quotas, self.field_cap, self.night_cap)
        open_ = sub.open_items([], 0)
        if not open_:
            return 0
        rows, lower, upper = sub._base_rows([], open_, False)
        status, x = _solve(-np.ones(len(open_)), rows, lower, upper, len(open_))
        if status == _INFEASIBLE:
            raise SelectorFailure("a maximum-cardinality programme reported infeasibility although the empty roster is feasible")
        chosen = [i for col, i in enumerate(open_) if x[col]]
        sub.verify(chosen, exact=False)
        return len(chosen)


def select_roster(items: list[Item], quotas: tuple[int, ...], *, field_cap: int = 1, night_cap: int = 1) -> dict:
    """``items`` in priority order. Returns ``{"feasible": True, "chosen": [indices ascending], "cells_covered": D}`` or
    ``{"feasible": False, "chosen": [], "max_selectable": M, "max_per_stratum_alone": [...]}``; raises ``SelectorFailure``."""
    if any(q < 0 for q in quotas) or field_cap < 1 or night_cap < 1:
        raise ValueError("quotas must be non-negative and caps positive")
    if any(not 0 <= i.stratum < len(quotas) for i in items):
        raise ValueError("an item's stratum has no quota")
    problem, total = _Problem(items, quotas, field_cap, night_cap), sum(quotas)
    if total == 0:
        return {"feasible": True, "chosen": [], "cells_covered": 0}
    best = problem.max_diversity()
    if best is None:
        largest = problem.max_cardinality()
        if largest >= total:
            raise SelectorFailure("contradiction: the exact-quota programme is infeasible but a full roster exists under the quota caps")
        return {"feasible": False, "chosen": [], "max_selectable": largest,
                "max_per_stratum_alone": [problem.max_cardinality((g,), capped=False) for g in range(len(quotas))]}
    d, witness = best
    witness = set(witness)
    chosen: list[int] = []
    rejected: set[Item] = set()  # an item interchangeable with an earlier rejected one cannot be accepted either
    for i in range(len(items)):
        if len(chosen) == total:
            break
        if not problem.compatible(chosen, i) or (field_cap == night_cap == 1 and items[i] in rejected):
            continue
        if i not in witness:
            full = problem.completion([*chosen, i], i + 1, d)
            if full is None:
                rejected.add(items[i])
                continue
            witness = set(full)
        chosen.append(i)
    if len(chosen) != total:
        raise SelectorFailure("contradiction: a feasible roster exists but the canonical walk did not complete it")
    problem.verify(chosen)
    covered = len({(items[i].stratum, items[i].cell) for i in chosen})
    if covered != d:
        raise SelectorFailure("contradiction: the canonical roster does not attain the certified diversity optimum")
    return {"feasible": True, "chosen": chosen, "cells_covered": d}
