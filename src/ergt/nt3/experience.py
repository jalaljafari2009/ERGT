"""Brain 01.1: one bounded, traced change of the final edge weights before the anchor reader. Research only.

    record, trace = experience.read(reader, text, genders, query, story_id, request)
    cap = experience.capture(reader, text, genders, query, story_id)      # one substrate pass
    record, trace = experience.replay(reader, cap, request)               # anchor reader and solver only

Nothing imports this module unless a caller asks for it, and no other module or object is changed. The substrate and
reader forwards are private copies compiled from the installed source, as in `runtime._patched_forward`. The formulas
of the arms live in the two vendored files under `_brain01`, which are loaded only if their bytes are the pinned ones.
Arms: observe (no change), D, E; in process only: probe (needs allow_probe=True) and F (replay with explicit deltas).
A refused request returns the reference reading with trace["status"] == "rejected".
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import inspect
import json
import sys
import textwrap
from dataclasses import dataclass, fields
from pathlib import Path

import torch

from . import data, kinship
from . import model as nt3_model
from . import runtime
from .anchors import SENTENCE_END
from .reader import NT3Reader
from ..core import physics_core

CONTRACT = "brain01.1/1"
WINDOW, REACH, NEAREST, MAX_SITES, WORLDS = 3, 8, 4, 512, 8
F_BOUND = 0.20
MAX_CELLS, MAX_EVENTS = 2000, 10_000
STAGES = ("pointer_scores", "endpoint", "relation_set", "decision")
_VENDORED = Path(__file__).resolve().parent / "_brain01"
_PINNED = {"geometry_contract": "42b2e6b1bfabab614f48dbd99cee4d94c4de4ee96d944ccad3b78da022f46212",
           "guarded_geometry": "416867698f32488b33147925635bd0c2e95ae565991d07a473b55997d1c7ab63"}


class CaptureError(RuntimeError):
    """The capture was altered or belongs to another reader. There is no safe reading to return."""


def _load_vendored(name: str):
    path = _VENDORED / f"{name}.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != _PINNED[name]:
        raise ImportError(f"{name} is not the pinned file")
    known = sys.modules.get(name)
    if known is not None:
        if Path(getattr(known, "__file__", None) or ".").resolve() != path:
            raise ImportError(f"another module named {name} is already loaded")
        return known
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, path))
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), "exec"), vars(module))      # the checked bytes, never a stale cache  # noqa: S102
    except BaseException:
        del sys.modules[name]
        raise
    return module


contract = _load_vendored("geometry_contract")
guard = _load_vendored("guarded_geometry")


# --- private copies of the two forwards -----------------------------------------------------------------------------

_MASK = 'edge_memory = edge_memory * obs["off_diagonal"][:, None].to(psi.dtype)'
SUBSTRATE_PATCHES = (
    (runtime._KERNEL_STATEMENT, runtime._PATCHED_STATEMENT),
    ("observe_spectrum: bool = False,", "observe_spectrum: bool = False, experience=None,"),
    ("for _ in range(self.config.field_steps):", "for _step in range(self.config.field_steps):"),
    (_MASK, "if experience is not None and _step + 1 == self.config.field_steps:\n"
            "            edge_memory = experience(edge_memory, valid_token_mask)\n"
            "        " + _MASK),
)
READER_PATCHES = (("return logits, where // self.slots", "return logits, where // self.slots, "
                   "{'pointer': pointer, 'person': person, 'where': where}"),)


def _patched(function, patches, namespace, name):
    source = textwrap.dedent(inspect.getsource(function))
    for old, new in patches:
        if source.count(old) != 1:
            raise RuntimeError(f"{name}: expected statement not found exactly once")
        source = source.replace(old, new)
    local: dict = {}
    exec(compile(source, f"<{name}>", "exec"), namespace, local)  # noqa: S102
    return local["forward"]


_experience_forward = _patched(physics_core.PhysicsNativeSubstrate.forward, SUBSTRATE_PATCHES,
                               vars(physics_core), "experience_substrate_forward")
_traced_reader_forward = _patched(nt3_model.AnchorReader.forward, READER_PATCHES,
                                  vars(nt3_model), "experience_reader_forward")


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


FILES = {"experience.py": _sha(__file__), "physics_core.py": _sha(physics_core.__file__),
         "model.py": _sha(nt3_model.__file__), **{f"{name}.py": digest for name, digest in _PINNED.items()}}


# --- sites, from visible text only ------------------------------------------------------------------------------------

_WORDS = frozenset(word for word in kinship.WORDS if "-" not in word)


def _sites(tokens, mention_positions):
    names, size = set(mention_positions), len(tokens)
    words = [t for t in range(size) if t not in names and tokens[t] in _WORDS]
    anchors = sorted({t for w in words for t in range(max(0, w - WINDOW), min(size, w + WINDOW + 1))} - names)
    masked = ["<start>"] * WINDOW + ["X" if t in names else tokens[t] for t in range(size)] + ["<end>"] * WINDOW
    found = []
    for a in anchors:
        near = sorted((abs(m - a), m - a) for m in names if abs(m - a) <= REACH)[:NEAREST]
        window = masked[a:a + 2 * WINDOW + 1]
        for _, offset in near:
            text = json.dumps([CONTRACT, window[:WINDOW], window[WINDOW], window[WINDOW + 1:], offset],
                              separators=(",", ":"))
            found.append((a, a + offset, hashlib.sha256(text.encode()).hexdigest()[:32]))
    return found[:MAX_SITES], len(found) > MAX_SITES


def sites(tokens, mention_positions) -> list[tuple[int, int, str]]:
    """(anchor, mention, pattern_id) in the order (anchor, |offset|, offset), at most MAX_SITES."""
    return _sites(tokens, mention_positions)[0]


def site_class(tokens, anchor: int, mention: int) -> int | None:
    """Class 0..15 of a cell: sign of the offset, distance 1 | 2 | 3-4 | 5-8, a sentence end strictly between.
    None outside the reach."""
    offset = mention - anchor
    if not 0 < abs(offset) <= REACH:
        return None
    bucket = (abs(offset) - 1).bit_length()
    low, high = sorted((anchor, mention))
    return 8 * (offset > 0) + 2 * bucket + any(token in SENTENCE_END for token in tokens[low + 1:high])


def site_classes(tokens, mention_positions) -> list[tuple[int, int, int]]:
    """(anchor, mention, class) for every site, in the order of `sites`."""
    return [(a, m, site_class(tokens, a, m)) for a, m, _ in sites(tokens, mention_positions)]


# --- request ------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Request:
    mode: str
    scope: str | None = None
    key: object = None
    snapshot: object = None
    ticket: object = None
    suspended: bool = False
    deltas: object = None


def _exact(raw, names, what, optional=()):
    if type(raw) is not dict or not set(names) <= set(raw) <= set(names) | set(optional):
        raise ValueError(f"{what}: missing or unknown fields")
    return raw


def _text(value, what):
    if type(value) is not str or not value.strip() or len(value) > 512:
        raise ValueError(f"{what}: expected a short text")
    return value


def _count(value, what):
    if type(value) is not int or value < 0:
        raise ValueError(f"{what}: expected a count")
    return value


def _key(raw):
    _exact(raw, ("scope", "pattern", "world", "direction"), "key")
    key = contract.Key(_text(raw["scope"], "key"), _text(raw["pattern"], "key"), raw["world"], raw["direction"])
    if type(key.direction) is not str or not contract.valid_key(key) or key.world >= WORLDS:
        raise ValueError("key: invalid")
    return key


def _texts(value, what):
    if type(value) is not list or len(value) > MAX_EVENTS:
        raise ValueError(f"{what}: expected a list")
    return [_text(item, what) for item in value]


def _snapshot(raw, key):
    _exact(raw, ("revision", "cutoff", "donor_ids", "revoked", "conflict", "events", "digest"), "snapshot")
    if type(raw["events"]) is not list or len(raw["events"]) > MAX_EVENTS:
        raise ValueError("snapshot: expected a list of events")
    names, events = [f.name for f in fields(guard.Evidence)], []
    for item in raw["events"]:
        _exact(item, names, "evidence")
        for name in ("event", "root", "episode"):
            _text(item[name], "evidence")
        if type(item["receipt"]) is not str or any(type(item[n]) is not bool for n in
                                                   ("independent", "verified_binding", "prior_derived")):
            raise ValueError("evidence: invalid field")
        events.append(guard.Evidence(**{**item, "key": _key(item["key"])}))
    view = guard.freeze(events, key, revision=raw["revision"], cutoff=raw["cutoff"],
                        donor_ids=_texts(raw["donor_ids"], "donor_ids"),
                        revoked=_texts(raw["revoked"], "revoked"), conflict=raw["conflict"])
    if raw["digest"] != view.digest:
        raise ValueError("snapshot: digest mismatch")
    return view


def _ticket(raw):
    if raw is None:
        return None
    _exact(raw, [f.name for f in fields(guard.Ticket)], "ticket")
    for name in ("scope_digest", "status", "record_digest"):
        _text(raw[name], "ticket")
    for name in ("exposed", "repaired", "harmed", "coverage_losses"):
        _count(raw[name], "ticket")
    return guard.Ticket(**raw)


def parse(raw, *, allow_probe: bool = False, allow_deltas: bool = False) -> Request:
    """The checked request. Every defect is a ValueError whose text contains no input."""
    mode = raw.get("mode") if type(raw) is dict else None
    if mode == "F" and allow_deltas:
        _exact(raw, ("mode", "deltas"), "request", ("contract",))
        if raw.get("contract", CONTRACT) != CONTRACT:
            raise ValueError("request: other contract")
        return Request("F", deltas=raw["deltas"])
    if type(mode) is not str or mode not in ("observe", "D", "E") and not (mode == "probe" and allow_probe):
        raise ValueError("request: mode not available")
    base, rest = ("contract", "mode", "scope", "key"), ("snapshot", "ticket", "suspended")
    _exact(raw, base if mode == "observe" else base + rest, "request", rest)
    if raw["contract"] != CONTRACT:
        raise ValueError("request: other contract")
    scope, key = _text(raw["scope"], "scope"), _key(raw["key"])
    if mode == "observe":
        return Request(mode, scope, key)
    if type(raw["suspended"]) is not bool:
        raise ValueError("request: suspended is not a flag")
    ticket = _ticket(raw["ticket"])
    if mode == "probe" and (ticket is not None or raw["suspended"]):
        raise ValueError("probes must be isolated")
    return Request(mode, scope, key, _snapshot(raw["snapshot"], key), ticket, raw["suspended"])


# --- the change of the raw final weights ------------------------------------------------------------------------------

def _guarded_arm(raw, valid, request, projected):
    read_ = guard.FrozenRead(raw, valid, projected, scope=request.scope, active_worlds=range(raw.size(1)))
    out, history = (read_.apply(request.snapshot, mode="probe") if request.mode == "probe" else
                    read_.apply(request.snapshot, request.ticket, mode="E", suspended=request.suspended))
    return out, [[*cell[1:], step.before, cast, step.reason, step.gap, step.delta] for cell, step, cast in history]


def _parent_arm(raw, valid, request, projected):
    view, snapshot = {}, request.snapshot
    if snapshot.status == "eligible":
        view = {snapshot.key: tuple((root, weight) for root, _, weight, _ in snapshot.entries)}
    out, _ = contract.apply_final(raw, valid, projected, view, request.scope, enabled=True)
    rows = []
    for site in projected:
        cell = site.cell()
        before, after = float(raw[cell]), float(out[cell])
        reason, gap, delta = snapshot.status, 0.0, 0.0
        if site.key.scope != request.scope:
            continue
        if before in (0.0, 1.0):
            reason = "boundary"
        elif site.key in view:
            gaps = [contract.log_odds(weight) - contract.log_odds(before) for _, weight in view[site.key]]
            reason = "no_consensus"
            if not min(gaps) <= 0 <= max(gaps):
                gap = sum(gaps) / len(gaps)
                delta = max(-0.20, min(0.20, gap))
                reason = "shifted" if after != before else "rounded"
        rows.append([*cell[1:], before, after, reason, gap, delta])
    return out, rows


def _delta_arm(raw, valid, deltas):
    """Arm F: explicit log-odds steps on raw cells, vectorised."""
    try:
        rows = torch.as_tensor(deltas, dtype=torch.float64)
    except (TypeError, ValueError, RuntimeError, OverflowError):
        raise ValueError("deltas: expected rows of world, row, col, delta") from None
    if rows.numel() == 0:
        return raw, []
    if rows.dim() != 2 or rows.size(1) != 4 or not bool(torch.isfinite(rows).all()):
        raise ValueError("deltas: expected finite rows of world, row, col, delta")
    where, step = rows[:, :3].long(), rows[:, 3]
    _, worlds, size, _ = raw.shape
    if bool((where != rows[:, :3]).any()) or bool((where < 0).any()) or bool(
            (where >= torch.tensor([worlds, size, size])).any()):
        raise ValueError("deltas: cell outside the tensor")
    if bool((step.abs() > F_BOUND).any()):
        raise ValueError("deltas: step above the bound")
    w, i, j = where.unbind(1)
    if torch.unique((w * size + i) * size + j).numel() != len(rows):
        raise ValueError("deltas: repeated cell")
    before = raw[0, w, i, j].double()
    outside = (i == j) | ~valid[0, i] | ~valid[0, j]
    boundary = (before <= 0) | (before >= 1)
    active = ~outside & ~boundary & (step != 0)
    safe = torch.where(active, before, torch.full_like(before, 0.5))
    moved = torch.sigmoid(torch.log(safe) - torch.log1p(-safe) + step)
    after = torch.where(active, moved, before).to(raw.dtype)
    if bool((((after <= 0) | (after >= 1)) & active).any()):
        raise ValueError("deltas: saturated in target dtype")
    changed = active & (after.double() != before)
    out = raw
    if bool(changed.any()):
        out = raw.clone()
        out[0, w[changed], i[changed], j[changed]] = after[changed]
    trace = []
    for cell, b, a, o, e, c, d in zip(where.tolist(), before.tolist(), after.tolist(), outside.tolist(),
                                      boundary.tolist(), changed.tolist(), step.tolist()):
        reason = "invalid_position" if o else "boundary" if e else "shifted" if c else "rounded" if d else "zero_delta"
        trace.append([*cell, b, a, reason, None, d if reason in ("shifted", "rounded") else 0.0])
    return out, trace


def _projected(request, found):
    return [] if request.key is None else [contract.Site(request.key, 0, a, m) for a, m, pattern in found
                                           if pattern == request.key.pattern]


def _intervene(raw, valid, request, found):
    """(weights, traced cells). `raw` itself is returned when no cell changes; it is never written."""
    if not torch.is_inference_mode_enabled():
        raise ValueError("inference mode only")
    if raw.device.type != "cpu" or raw.dim() != 4 or raw.size(0) != 1 or raw.size(1) != WORLDS:
        raise ValueError("expected one example on the CPU with eight worlds")
    if request.mode == "F":
        return _delta_arm(raw, valid, request.deltas)
    projected = _projected(request, found)
    if request.mode == "observe":
        return raw, [[*site.cell()[1:], float(raw[site.cell()]), float(raw[site.cell()]), "observed", 0.0, 0.0]
                     for site in projected]
    return (_parent_arm if request.mode == "D" else _guarded_arm)(raw, valid, request, projected)


# --- running the reader -----------------------------------------------------------------------------------------------

class _Fixed:
    """Stands where the model stands in the unmodified `NT3Reader.read`, which then builds the record."""

    def __init__(self, model, run) -> None:
        self.parameters, self._run = model.parameters, run

    def __call__(self, batch):
        return self._run(batch)


def _record(reader, run, args) -> dict:
    return NT3Reader(_Fixed(reader.model, run), reader.vocabulary, reader.rules, reader.name, reader.seed,
                     reader.checkpoint_sha256).read(*args)


def _check_model(reader) -> None:
    model = reader.model
    if not isinstance(getattr(model, "reader", None), nt3_model.AnchorReader) or not isinstance(
            getattr(model, "substrate", None), runtime.KernelSubstrate):
        raise ValueError("anchor reader on the ERGT substrate only")
    if model.substrate.kernel != "identity":
        raise ValueError("kernel identity only")
    if model.reader.edge_features != WORLDS or model.substrate.config.n_worlds != WORLDS:
        raise ValueError("the reader must see eight world weights")
    if reader.device.type != "cpu" or model.training:
        raise ValueError("evaluation on the CPU only")


def _masked(raw, valid):
    pair = valid[:, :, None] & valid[:, None, :] & ~torch.eye(valid.size(1), dtype=torch.bool)[None]
    return raw * pair[:, None].to(raw.dtype)


def _point(model, psi, batch, weights) -> dict:
    logits, anchors, inside = _traced_reader_forward(model.reader, psi, batch, weights, return_anchors=True)
    return {"pair_logits": logits, "anchor_tokens": anchors, **inside}


def _bytes(tensor) -> bytes:
    return tensor.contiguous().numpy().tobytes()


def _same_bits(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and _bytes(a) == _bytes(b)


def _from_bytes(buffer, digest, shape):
    if hashlib.sha256(buffer).hexdigest() != digest:
        raise CaptureError("the captured bytes changed")
    return torch.frombuffer(bytearray(buffer), dtype=torch.float32).view(shape)


@dataclass(frozen=True)
class Capture:
    args: tuple                 # text, genders, query, story_id
    batch: data.Batch
    raw: bytes                  # final edge weights before the off-diagonal mask, float32 [1, 8, T, T]
    raw_sha256: str
    psi: bytes                  # float32 [1, T, H]
    psi_sha256: str
    shape: tuple
    psi_shape: tuple
    valid: torch.Tensor
    sites: tuple
    truncated: bool
    record: dict                # the reference record
    out: dict                   # the reference reader tensors
    bindings: tuple             # the reference bindings
    checkpoint_sha256: str

    def raw_tensor(self) -> torch.Tensor:
        """A private copy of the raw weights [1, 8, T, T]."""
        return _from_bytes(self.raw, self.raw_sha256, self.shape)


def capture(reader, text, genders, query, story_id: str = "story") -> Capture:
    """One substrate pass with the hook only looking. Raises ValueError for a model or an input that is not supported."""
    _check_model(reader)
    args, seen = (text, dict(genders), tuple(query), story_id), {}

    def run(batch):
        def look(edge_memory, valid):
            seen["raw"] = edge_memory.clone()
            return edge_memory
        state = _experience_forward(reader.model.substrate, batch.token_ids, batch.valid, identity_fibre=batch.fibre,
                                    experience=look)
        if not _same_bits(_masked(seen["raw"], batch.valid), state["world_edge_weight"]):
            raise CaptureError("the mask after the hook is not the expected one")
        out = _point(reader.model, state["psi"], batch, state["world_edge_weight"])
        seen.update(batch=batch, psi=state["psi"], out=out)
        return out

    record = _record(reader, run, args)
    batch, raw, psi = seen["batch"], _bytes(seen["raw"]), _bytes(seen["psi"])
    found, truncated = _sites(batch.stories[0].tokens, batch.stories[0].mention_positions)
    with torch.inference_mode():
        bindings = tuple(_bindings(record, seen["out"], batch, seen["raw"], frozenset()))
    return Capture(args, batch, raw, hashlib.sha256(raw).hexdigest(), psi, hashlib.sha256(psi).hexdigest(),
                   tuple(seen["raw"].shape), tuple(seen["psi"].shape), batch.valid.clone(), tuple(found), truncated,
                   record, seen["out"], bindings, reader.checkpoint_sha256)


# --- trace ----------------------------------------------------------------------------------------------------------------

def _bindings(record, out, batch, raw, on) -> list[dict]:
    events = record["events"]
    if not events:
        return []
    story = batch.stories[0]
    index = {name: position for position, name in enumerate(story.names)}
    a = torch.tensor([index[e["source"]] for e in events])
    b = torch.tensor([index[e["target"]] for e in events])
    kind = torch.tensor([kinship.WORD_INDEX[e["relation"]] - 1 for e in events])
    slots = out["pointer"].size(3)
    flat = out["where"][0, a, b, kind]
    token, slot = flat // slots, flat % slots
    positions, entities = batch.mention_positions[0], batch.mention_entities[0]
    roles = []
    for role, entity in ((0, a), (1, b)):
        person = out["person"][0][token, :, slot, role]                                   # [N, E]
        pointer = out["pointer"][0][token, :, slot, role]                                 # [N, M]
        mention = positions[pointer.masked_fill(entities[None] != entity[:, None], float("-inf")).argmax(1)]
        own = person.gather(1, entity[:, None])[:, 0]
        rival = person.scatter(1, entity[:, None], float("-inf")).amax(1)
        top = person.topk(2, dim=1)
        roles.append((mention.tolist(), (own - rival).tolist(), top.indices.tolist(), top.values.tolist(),
                      raw[0][:, token, mention].T.tolist(), raw[0][:, mention, token].T.tolist()))
    rows = []
    for n, (event, t, s) in enumerate(zip(events, token.tolist(), slot.tolist())):
        source, target = ([column[n] for column in role] for role in roles)
        rows.append({"event": event["event_id"], "source": int(a[n]), "target": int(b[n]), "relation": event["relation"],
                     "anchor": t, "slot": s, "source_mention": source[0], "target_mention": target[0],
                     "margin": [source[1], target[1]], "score_margin": event["score_margin"],
                     "source_top2": [list(pair) for pair in zip(source[2], source[3])],
                     "target_top2": [list(pair) for pair in zip(target[2], target[3])],
                     "weights": {"source": [source[4], source[5]], "target": [target[4], target[5]]},
                     "on_site": (t, source[0]) in on or (t, target[0]) in on})
    return rows


def _relations(bindings):
    return [[b["source"], b["relation"], b["target"], b["anchor"]] for b in bindings]


def _describe(request, raw, raw_sha, cells, found, truncated, batch, reference, result, psi_identical, scope_key) -> dict:
    (ref_record, ref_out, before), (record, out) = reference, result
    on = {(a, m) for a, m, pattern in found if scope_key is None or pattern == scope_key.pattern}
    after = _bindings(record, out, batch, raw, on)
    shift = float((out["pointer"] - ref_out["pointer"]).abs().max())
    ends = lambda rows: {(b["source"], b["relation"], b["target"]):
                         (b["anchor"], b["slot"], b["source_mention"], b["target_mention"]) for b in rows}
    old, new = ends(before), ends(after)
    answer = lambda r: (r["decision"]["answer"], r["decision"]["status"])
    differs = dict(zip(STAGES, (not _same_bits(out["pointer"], ref_out["pointer"]),
                                any(old[k] != new[k] for k in old.keys() & new.keys()),
                                old.keys() != new.keys(), answer(record) != answer(ref_record))))
    snapshot, mode = request.snapshot, request.mode
    q = u = valid_ticket = None
    if snapshot is not None:
        q = snapshot.q
        if mode == "E":
            u = guard.guarded(0.5, request.key, snapshot, request.ticket, suspended=request.suspended).u
            valid_ticket = guard.guarded(0.5, request.key, snapshot, request.ticket).u == 1.0
        elif mode == "probe":
            u = 1.0
    changed = sum(cell[3] != cell[4] for cell in cells)
    trace = {"contract": CONTRACT, "mode": mode, "arm": {"observe": "C"}.get(mode, mode),
             "status": "observed" if mode == "observe" else "applied", "scope": request.scope,
             "key": None if request.key is None else {f.name: getattr(request.key, f.name) for f in fields(request.key)},
             "kernel": "identity", "psi_identical": psi_identical, "raw_sha256": raw_sha, "files": dict(FILES),
             "snapshot_digest": snapshot and snapshot.digest, "snapshot_status": snapshot and snapshot.status,
             "q": q, "u": u, "ticket_valid": valid_ticket, "suspended": request.suspended,
             "sites": len(found), "truncated": truncated, "site_list": [list(site) for site in found],
             "cells_projected": len(cells), "cells_changed": changed, "cells": cells[:MAX_CELLS],
             "cells_digest": hashlib.sha256(json.dumps(cells).encode()).hexdigest(), "bindings": after,
             "decision": list(answer(record)),
             "reference": {"relations": _relations(before), "answer": answer(ref_record)[0],
                           "status": answer(ref_record)[1]},
             "first_difference": next((stage for stage in STAGES if differs[stage]), None),
             "stages_changed": [stage for stage in STAGES if differs[stage]], "max_pointer_shift": shift}
    if not changed and (trace["first_difference"] is not None or record != ref_record):
        raise ValueError("parity: the reading moved without a changed cell")
    return trace


def _rejected(raw_request, error) -> dict:
    mode = raw_request.get("mode") if type(raw_request) is dict else None
    print(f"experience: control failure, reference reading returned: {error}", file=sys.stderr)
    return {"contract": CONTRACT, "mode": mode if type(mode) is str and len(mode) <= 16 else None,
            "status": "rejected", "reason": str(error)}


# --- entry points -----------------------------------------------------------------------------------------------------

def read(reader, text, genders, query, story_id: str = "story", raw_request=None, *,
         allow_probe: bool = False) -> tuple[dict, dict]:
    """The reference reading by the unmodified model, then a live pass with the hook in the last field step."""
    args, base = (text, genders, query, story_id), {}

    def plain(batch):
        base.update(batch=batch, out=reader.model(batch))
        return base["out"]

    reference = _record(reader, plain, args)                # an input the reader refuses raises here, as without the hook
    try:
        request = parse(raw_request, allow_probe=allow_probe)
        _check_model(reader)
        batch, state, live = base["batch"], base["out"]["state"], {}
        found, truncated = _sites(batch.stories[0].tokens, batch.stories[0].mention_positions)

        def hook(edge_memory, valid):
            live["raw"] = edge_memory.clone()
            weights, live["cells"] = _intervene(live["raw"], valid, request, found)
            return weights

        def run(own):
            changed = _experience_forward(reader.model.substrate, own.token_ids, own.valid, identity_fibre=own.fibre,
                                          experience=hook)
            live.update(state=changed, out=_point(reader.model, changed["psi"], own, changed["world_edge_weight"]))
            return live["out"]

        record = _record(reader, run, args)
        with torch.inference_mode():
            if not _same_bits(_masked(live["raw"], batch.valid), state["world_edge_weight"]):
                raise ValueError("parity: the hook did not see the reference geometry")
            if not _same_bits(live["state"]["psi"], state["psi"]):
                raise ValueError("parity: the token states moved")
            untouched = _point(reader.model, state["psi"], batch, state["world_edge_weight"])
            before = _bindings(reference, untouched, batch, live["raw"], frozenset())
            trace = _describe(request, live["raw"], hashlib.sha256(_bytes(live["raw"])).hexdigest(), live["cells"],
                              found, truncated, batch, (reference, untouched, before), (record, live["out"]), True, request.key)
        return record, trace
    except ValueError as error:
        return reference, _rejected(raw_request, error)


def replay(reader, captured: Capture, raw_request, *, allow_probe: bool = False) -> tuple[dict, dict]:
    """Anchor reader and solver on the captured states, always from the raw bytes. Never runs the substrate."""
    if captured.checkpoint_sha256 != reader.checkpoint_sha256:
        raise CaptureError("the capture belongs to another checkpoint")
    batch = captured.batch
    try:
        request = parse(raw_request, allow_probe=allow_probe, allow_deltas=True)
        with torch.inference_mode():
            raw = captured.raw_tensor()
            psi = _from_bytes(captured.psi, captured.psi_sha256, captured.psi_shape)
            weights, cells = _intervene(raw, captured.valid, request, captured.sites)
            out = _point(reader.model, psi, batch, _masked(weights, captured.valid))
            record = _record(reader, lambda own: out, captured.args)
            trace = _describe(request, raw, captured.raw_sha256, cells, captured.sites, captured.truncated, batch,
                              (captured.record, captured.out, captured.bindings), (record, out), True, request.key)
        return record, trace
    except ValueError as error:
        return copy.deepcopy(captured.record), _rejected(raw_request, error)
