"""Brain 01.1, one frozen directional pattern per pilot. Python 3.10+.

The trusted research adapter owns evidence lineage, checking, scope permissions,
monotone cutoffs, the durable withdrawal ledger and the raw ERGT forward call.
This reference neither authenticates receipts nor opens a model.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from typing import Optional

from geometry_contract import Key, Site, valid_key, log_odds

EPS = 0.20
POLICY = "brain-01.1/exact-two-roots/q=n/(n+2)/binary-u/one-direction/v1"


def _id(s):
    return type(s) is str and bool(s.strip())


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False,
                             separators=(',', ':')).encode()).hexdigest()


def _number(v):
    return type(v) in (int, float) and math.isfinite(v)


@dataclass(frozen=True)
class Evidence:
    event: str
    root: str                 # collapsed upstream, including copies and inverses
    episode: str
    commit: int
    key: Key
    raw: float                # always the unassisted donor weight
    receipt: str = ""         # independent check of the specific binding
    independent: bool = False
    verified_binding: bool = False
    prior_derived: bool = True # fail closed by default


@dataclass(frozen=True)
class Snapshot:
    key: Key
    revision: str             # model, matcher, checker, verifier, panel and policy
    cutoff: int
    donor_ids: frozenset[str] # includes revoked or filtered donors
    entries: tuple            # one observation per independent root
    status: str
    digest: str

    @property
    def q(self):
        n = len(self.entries)
        return n / (n + 2.0) if self.status == "eligible" else 0.0


def freeze(events, key, *, revision, cutoff, donor_ids, revoked=(), conflict=False):
    """Full replay oracle. Supply current durable tombstones and a trusted donor allowlist."""
    if not valid_key(key) or not _id(key.scope) or not _id(key.pattern) or not _id(revision):
        raise ValueError("bad key or revision")
    if type(cutoff) is not int or cutoff < 0 or type(conflict) is not bool:
        raise ValueError("bad snapshot boundary")
    if isinstance(donor_ids, str) or isinstance(revoked, str):
        raise ValueError("expected collections of opaque IDs")
    donors, dead = frozenset(donor_ids), frozenset(revoked)
    if not all(_id(x) for x in donors | dead):
        raise ValueError("invalid provenance")
    seen, groups = {}, defaultdict(set)
    for o in events:
        if not all(_id(x) for x in (o.event, o.root, o.episode)) or not valid_key(o.key):
            raise ValueError("malformed evidence")
        if type(o.commit) is not int or o.commit < 0:
            raise ValueError("bad commit")
        if o.commit > cutoff:
            continue
        if seen.setdefault(o.event, o) != o:
            raise ValueError("event ID collision")
        if (o.key != key or o.root in dead or o.episode not in donors
                or o.independent is not True or o.verified_binding is not True
                or o.prior_derived is not False or not _id(o.receipt)):
            continue
        if not _number(o.raw) or not 0 < o.raw < 1:
            raise ValueError("bad unassisted weight")
        groups[o.root].add((o.episode, float(o.raw), o.receipt))
    # Copies sharing a root, episode, value and receipt count once. Conflicting
    # observations or multiple identities for a single source fail closed.
    entries = tuple((r, *x) for r in sorted(groups) for x in sorted(groups[r]))
    episodes = [x[1] for x in entries]
    receipts = [x[3] for x in entries]
    if conflict or any(len(s) > 1 for s in groups.values()):
        state = "conflict"
    elif len(set(episodes)) != len(entries) or len(set(receipts)) != len(entries):
        state = "dependent"
    elif len(entries) < 2:
        state = "insufficient"
    else:
        state = "eligible"
    token = _digest([POLICY, EPS, asdict(key), revision, cutoff, sorted(donors),
                     sorted(dead), state, entries])
    return Snapshot(key, revision, cutoff, donors, entries, state, token)


@dataclass(frozen=True)
class Check:
    """Evaluator-only record, never passed to the reader or action selector."""
    episode: str
    changed_cell: bool
    gold_links: frozenset[str]
    c_links: frozenset[str]
    probe_links: frozenset[str]
    gold: Optional[str]       # None means unsupported
    c: Optional[str]          # None means abstain
    probe: Optional[str]


@dataclass(frozen=True)
class Ticket:
    scope_digest: str
    status: str
    exposed: int
    repaired: int
    harmed: int
    coverage_losses: int
    record_digest: str

    @property
    def u(self):
        return float(self.status == "permitted")


def calibrate(view, checks, *, calibration_ids, held_out_ids):
    """Run off-path on a predeclared calibration split only. No fitting to scored cases."""
    if isinstance(calibration_ids, str) or isinstance(held_out_ids, str):
        raise ValueError("expected case IDs")
    ids, sealed = tuple(calibration_ids), tuple(held_out_ids)
    if not (3 <= len(ids) <= 4 and len(set(ids)) == len(ids) and 4 <= len(sealed) <= 8
            and len(set(sealed)) == len(sealed) and all(_id(x) for x in ids + sealed)):
        raise ValueError("bad predeclared panel")
    if set(ids) & set(sealed) or view.donor_ids & set(ids + sealed):
        raise ValueError("episode overlap")
    checks = tuple(checks)
    if tuple(e.episode for e in checks) != ids:
        raise ValueError("missing, reordered or unexpected calibration row")
    exposed = repaired = harmed = coverage_losses = 0
    audit = []
    for c in checks:
        links = (c.gold_links, c.c_links, c.probe_links)
        if any(type(s) is not frozenset or not all(_id(a) for a in s) for s in links):
            raise ValueError("invalid directed link sets")
        if type(c.changed_cell) is not bool or any(x is not None and not _id(x)
                                                  for x in (c.gold, c.c, c.probe)):
            raise ValueError("invalid outcome")
        if not c.changed_cell and (c.c_links != c.probe_links or c.c != c.probe):
            raise ValueError("different readings without exposure")
        if c.changed_cell and view.status != "eligible":
            raise ValueError("unexpected exposure")
        exposed += int(c.changed_cell)
        repaired += int(bool((c.probe_links - c.c_links) & c.gold_links))
        lost_link = bool((c.c_links - c.probe_links) & c.gold_links)
        added_false = bool((c.probe_links - c.c_links) - c.gold_links)
        changed_wrong = c.probe is not None and c.probe != c.gold and c.probe != c.c
        lost_correct = c.c is not None and c.c == c.gold and c.probe != c.c
        coverage_losses += int(c.c is not None and c.probe is None)
        harmed += int(lost_link or added_false or changed_wrong or lost_correct)
        audit.append([c.episode, c.changed_cell, *map(sorted, links), c.gold, c.c, c.probe])
    state = ("quarantined" if harmed or coverage_losses else "permitted" if exposed >= 2 and repaired >= 1
             and view.status == "eligible" else "unproven")
    return Ticket(view.digest, state, exposed, repaired, harmed, coverage_losses,
                  _digest([view.digest, ids, sealed, audit]))


@dataclass(frozen=True)
class Step:
    before: float
    after: float
    reason: str
    r: float
    q: float
    u: float
    gap: float
    delta: float


def _step(raw, key, view, u):
    if not _number(raw) or not 0 <= raw <= 1 or not valid_key(key):
        raise ValueError("invalid geometry")
    r = float(view.key == key)
    q = view.q
    def keep(reason):
        return Step(raw, raw, reason, r, q, u, 0., 0.)
    if raw in (0., 1.):
        return keep("boundary")
    if not r:
        return keep("irrelevant")
    if view.status != "eligible":
        return keep(view.status)
    z = log_odds(raw)
    gaps = [log_odds(w) - z for _, _, w, _ in view.entries]
    if min(gaps) <= 0 <= max(gaps):
        return keep("no_consensus")
    d = math.fsum(gaps) / len(gaps)
    delta = EPS * r * q * u * math.tanh(d)
    if not delta:
        return Step(raw, raw, "utility_off", r, q, u, d, 0.)
    x = z + delta
    y = 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))
    if not 0 < y < 1:
        raise ValueError("saturated")
    return Step(raw, y, "shifted" if y != raw else "rounded", r, q, u, d, delta)


def guarded(raw, key, view, ticket=None, *, suspended=False):
    """E is default-off without a matching trusted ticket and a clear live veto."""
    if type(suspended) is not bool:
        raise ValueError("missing safety state")
    valid = (isinstance(ticket, Ticket) and ticket.scope_digest == view.digest
             and ticket.u == 1 and ticket.exposed >= 2 and ticket.repaired >= 1
             and ticket.harmed == 0 and ticket.coverage_losses == 0 and _id(ticket.record_digest))
    return _step(raw, key, view, float(valid and not suspended))


def shadow(raw, key, view):
    """Isolated evaluator only. Never dispatch an action or create support from this."""
    return _step(raw, key, view, 1.)


class FrozenRead:
    """Capture once on the actual unmodified final-step weights before masking.

    The adapter supplies authorized active sites, batch one on CPU in inference
    mode. Hold the object only inside a single forward. Replays use the original
    cell, never a previous assisted output. The caller owns the immutable input.
    """
    def __init__(self, raw, valid, sites, *, scope, active_worlds):
        b, nw, n, m = raw.shape
        if b != 1 or n != m or tuple(valid.shape) != (1, n) or not _id(scope):
            raise ValueError("bad shape or scope")
        if getattr(raw, 'requires_grad', False):
            raise ValueError("inference only")
        active = frozenset(active_worlds)
        if any(type(w) is not int or not 0 <= w < nw for w in active):
            raise ValueError("bad active world list")
        self._raw, self._cells, self._scope = raw, {}, scope
        for site in sites:
            if not isinstance(site, Site):
                raise ValueError("expected a projected site")
            cell = site.cell()
            if any(type(i) is not int or not 0 <= i < n0 for i, n0 in zip(cell, raw.shape)):
                raise ValueError("bad cell index")
            _, w, i, j = cell
            if site.key.scope != scope or w not in active or i == j or not (
                    bool(valid[0, i]) and bool(valid[0, j])):
                continue
            if cell in self._cells:
                raise ValueError("overlapping projections")
            self._cells[cell] = site.key, float(raw[cell])

    def apply(self, view, ticket=None, *, mode="off", suspended=False):
        if mode == "off":
            return self._raw, ()
        if mode not in ("E", "probe"):
            raise ValueError("unknown arm")
        if mode == "probe" and (ticket is not None or suspended is not False):
            raise ValueError("probes must be isolated")
        if view.key.scope != self._scope:
            return self._raw, ()
        out, history = self._raw, []
        for cell, (key, w) in self._cells.items():
            if float(self._raw[cell]) != w:
                raise ValueError("base tensor changed")
            st = (shadow(w, key, view) if mode == "probe" else
                  guarded(w, key, view, ticket, suspended=suspended))
            if w != st.after:
                if out is self._raw:
                    out = self._raw.clone()
                out[cell] = st.after
                if not 0 < float(out[cell]) < 1:
                    raise ValueError("saturated in target dtype")
            history.append((cell, st, float(out[cell])))  # last field is the actual cast value
        return out, tuple(history)
