"""Executable semantics for one proposed research intervention.

Pure Python. The application must verify evidence, identity and event order.
This example does not read a model or authenticate contributors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from collections import defaultdict


@dataclass(frozen=True)
class Key:
    # Opaque local IDs. Scope includes project, schema and model revisions.
    scope: str
    pattern: str
    world: int
    direction: str  # anchor_to_mention or mention_to_anchor


@dataclass(frozen=True)
class Observation:
    event: str
    root: str       # independently established evidence lineage
    episode: str
    key: Key
    weight: float   # earlier unassisted local weight for this role
    verified: bool
    derived_from_prior: bool = False


def valid_key(k):
    return (isinstance(k, Key) and bool(k.scope) and bool(k.pattern)
            and type(k.world) is int and k.world >= 0
            and k.direction in ('anchor_to_mention', 'mention_to_anchor'))


def log_odds(w):
    return math.log(w) - math.log1p(-w)


def materialize(observations, withdrawn_roots, current_episode, current_scope):
    """Build a small reference view from a committed pre-episode snapshot.

    Input is supplied by the trusted adapter. Exclude any unresolved mapping,
    opposition or unverified lineage upstream. Root tombstones win on replay.
    This slow rebuild is a test oracle for the existing incremental store.
    """
    if not current_scope or not current_episode:
        raise ValueError("unknown active scope or episode")
    events, by_key = {}, defaultdict(lambda: defaultdict(set))
    dead = set(withdrawn_roots)
    for o in observations:
        if not o.event or not o.root or not o.episode or not valid_key(o.key):
            raise ValueError("unusable evidence identifier")
        if events.setdefault(o.event, o) != o:
            raise ValueError("event ID reused with different content")
        if (o.key.scope != current_scope or o.root in dead
                or o.episode == current_episode or o.verified is not True
                or o.derived_from_prior is not False):
            continue
        if not 0.0 < o.weight < 1.0:
            raise ValueError("invalid verified weight")
        by_key[o.key][o.root].add(o.weight)
    view = {}
    for key, groups in by_key.items():
        if len(groups) < 2 or any(len(x) != 1 for x in groups.values()):
            continue
        view[key] = tuple((r, next(iter(groups[r]))) for r in sorted(groups))
    return view


@dataclass(frozen=True)
class Site:
    key: Key
    batch: int
    anchor: int
    mention: int

    def cell(self):
        if not valid_key(self.key):
            raise ValueError("invalid site key")
        a, m = self.anchor, self.mention
        if self.key.direction == 'mention_to_anchor':
            a, m = m, a
        return self.batch, self.key.world, a, m


def shift(w, supports, bound=0.20):
    """One bounded log-odds step toward concordant prior weights.

    The bound is a pilot design choice, independent of the A3 solver margin.
    """
    if not math.isfinite(w) or not 0.0 <= w <= 1.0:
        raise ValueError("invalid current weight")
    if not math.isfinite(bound) or not (0 < bound <= 0.20):
        raise ValueError("invalid bound")
    if w in (0.0, 1.0) or len(supports) < 2:
        return w
    if len({root for root, _ in supports}) != len(supports):
        raise ValueError("repeated support")
    if not all(root and 0.0 < v < 1.0 for root, v in supports):
        raise ValueError("invalid support")
    base = log_odds(w)
    delta = [log_odds(v) - base for _, v in supports]
    if min(delta) <= 0 <= max(delta):
        return w
    change = max(-bound, min(bound, math.fsum(delta) / len(delta)))
    z = base + change
    if z < 0:
        v = math.exp(z)
        return v / (1.0 + v)
    return 1.0 / (1.0 + math.exp(-z))


def apply_final(weights, valid, sites, view, scope, enabled=False):
    """Optional single-example CPU hook for the final edge-memory update.

    Expect [1,W,N,N] and [1,N]. Call before the final off-diagonal mask.
    The caller must be in inference mode. Capture an unmodified reference
    separately. Use only sites projected from pre-query observable patterns.
    """
    if not enabled:
        return weights, []
    if not scope or getattr(weights, "requires_grad", False):
        raise ValueError("inference with a known scope only")
    b, worlds, n, m = weights.shape
    if b != 1 or m != n or tuple(valid.shape) != (1,n):
        raise ValueError("expected one square example")
    out, changes, used = weights, [], set()
    for site in sites:
        if site.key.scope != scope or site.key not in view:
            continue
        cell = site.cell()
        if not all(type(i) is int and 0 <= i < stop for i, stop in zip(cell, weights.shape)):
            raise ValueError("invalid cell")
        _, _, i, j = cell
        if i == j or not bool(valid[0,i]) or not bool(valid[0,j]):
            continue
        if cell in used:
            raise ValueError("multiple projections onto a cell")
        used.add(cell)
        before = float(weights[cell])
        after = shift(before, view[site.key])
        if before == after:
            continue
        if out is weights:
            out = weights.clone()
        out[cell] = after
        measured = float(out[cell])
        if not 0.0 < measured < 1.0:
            raise ValueError("weight saturated in destination dtype")
        if measured != before:
            changes.append((cell, before, measured, tuple(r for r, _ in view[site.key])))
    return out, changes
