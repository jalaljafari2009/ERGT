"""Checks of ergt.nt3.experience. Run with python -B tests/check_experience.py [--kit DIR] [--home DIR] [--checkpoint].

Without options the model has random weights and nothing outside the repository is needed. --kit adds the two unchanged
kit test files, run against the vendored modules. --home adds the refusals of the reader program in that folder.
--checkpoint repeats the model checks with the checkpoint named in the config of --home.
"""
import argparse
import contextlib
import copy
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

torch.set_num_threads(2)
from ergt.nt3 import data, experience as X, kinship, model as M  # noqa: E402
from ergt.nt3.reader import NT3Reader, UnsupportedInputError, make_story  # noqa: E402

ADDED = {"src/ergt/nt3/experience.py", "src/ergt/nt3/_brain01/geometry_contract.py",
         "src/ergt/nt3/_brain01/guarded_geometry.py", "src/ergt/optimized/__init__.py",
         "src/ergt/optimized/frontier.py", "src/ergt/profiles.py"}
TEXT = ("[Ava] took her brother [Ben] to the park. [Ben] and his wife [Cleo] had lunch. "
        "[Cleo] called her daughter [Dora]. The sister of [Dora] is [Eve].")
GENDERS = {"Ava": "female", "Ben": "male", "Cleo": "female", "Dora": "female", "Eve": "female"}
ARGS = (TEXT, GENDERS, ("Ava", "Dora"), "check-1")
SCOPE = "check/brain01.1"
OPTIONS = argparse.Namespace(kit=None, home=None, checkpoint=False)
_reader = None


def reader():
    global _reader
    if _reader is None and OPTIONS.checkpoint:
        config = json.loads((OPTIONS.home / "config.json").read_text(encoding="utf-8"))
        os.environ["ERGT_HOME"] = config["ergt_home"]
        _reader = NT3Reader.from_checkpoint(config["checkpoints"]["kinship_text"]["path"])
    elif _reader is None:
        vocabulary = data.Vocabulary.fit([make_story(*ARGS)], min_count=1)
        torch.manual_seed(11)
        net = M.build_model("ergt_identity", len(vocabulary), symbols=vocabulary.symbols, reader="anchor_stencil")
        with torch.no_grad():
            net.reader.relation[-1].bias += 9.0            # so that the random reader states relations
        _reader = NT3Reader(net.eval().requires_grad_(False), vocabulary, {}, "ergt_identity", 11, "random")
    return _reader


def canonical(record):
    return json.dumps(record).encode()


def key(pattern, world=0, direction="anchor_to_mention", scope=SCOPE):
    return {"scope": scope, "pattern": pattern, "world": world, "direction": direction}


def request(mode, k, weights=(0.8, 0.9), *, permitted=True, scope=SCOPE, suspended=False, **changes):
    events = [{"event": f"e{n}", "root": f"r{n}", "episode": f"p{n}", "commit": n, "key": k, "raw": w, "receipt": f"c{n}",
               "independent": True, "verified_binding": True, "prior_derived": False} for n, w in enumerate(weights)]
    snap = {"revision": "v1", "cutoff": 9, "donor_ids": [f"p{n}" for n in range(len(weights))] or ["p0"], "revoked": [],
            "conflict": False, "events": events, **changes}
    view = X.guard.freeze([X.guard.Evidence(**{**e, "key": X.contract.Key(**e["key"])}) for e in events],
                          X.contract.Key(**k), **{n: v for n, v in snap.items() if n != "events"})
    snap["digest"] = view.digest
    ticket = None
    if permitted and mode != "probe":
        ticket = asdict(X.guard.Ticket(view.digest, "permitted", 2, 1, 0, 0, "synthetic"))
    return {"contract": X.CONTRACT, "mode": mode, "scope": scope, "key": k, "snapshot": snap, "ticket": ticket,
            "suspended": suspended}


def observe(k):
    return {"contract": X.CONTRACT, "mode": "observe", "scope": SCOPE, "key": k}


class Files(unittest.TestCase):
    def test_no_existing_file_changed_and_only_three_added(self):
        listed = [line.split(" ", 1) for line in
                  (ROOT / "tests/reference_2a1b6fc.txt").read_text(encoding="utf-8").splitlines()]
        for blob, name in listed:
            raw = (ROOT / name).read_bytes()
            self.assertEqual(hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest(), blob, name)
        present = {p.relative_to(ROOT).as_posix() for p in (ROOT / "src").rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts and ".egg-info" not in str(p)}
        self.assertEqual(present - {name for _, name in listed}, ADDED)

    def test_other_code_never_names_the_hook(self):
        for path in (ROOT / "src").rglob("*.py"):
            if path.relative_to(ROOT).as_posix() not in ADDED - {"src/ergt/profiles.py"}:
                self.assertNotIn("experience", path.read_text(encoding="utf-8"), path.name)

    def test_vendored_bytes_are_pinned_and_a_stranger_is_refused(self):
        self.assertIs(sys.modules["guarded_geometry"], X.guard)
        self.assertIs(X.guard.Key, X.contract.Key)
        stranger = type(sys)("geometry_contract")
        stranger.__file__ = str(ROOT / "elsewhere.py")
        with mock.patch.dict(sys.modules, geometry_contract=stranger), self.assertRaises(ImportError):
            X._load_vendored("geometry_contract")
        with mock.patch.dict(X._PINNED, geometry_contract="0" * 64), self.assertRaises(ImportError):
            X._load_vendored("geometry_contract")

    def test_patches_are_present_and_a_missing_statement_is_refused(self):
        names = X._experience_forward.__code__.co_varnames
        self.assertIn("experience", names)
        self.assertIn("_step", names)
        self.assertIn("_mixing_kernel", X._experience_forward.__code__.co_names)
        self.assertEqual(len(X.SUBSTRATE_PATCHES), 4)
        self.assertNotIn("experience", type(reader().model.substrate).forward.__code__.co_varnames)
        with self.assertRaises(RuntimeError):
            X._patched(M.AnchorReader.forward, (("no such statement", ""),), {}, "x")


class Sites(unittest.TestCase):
    def setUp(self):
        self.story = make_story(*ARGS)
        self.found = X.sites(self.story.tokens, self.story.mention_positions)

    def test_order_reach_and_names(self):
        names = set(self.story.mention_positions)
        self.assertTrue(self.found)
        self.assertEqual(self.found, sorted(self.found, key=lambda s: (s[0], abs(s[1] - s[0]), s[1])))
        words = [t for t, w in enumerate(self.story.tokens) if w in ("brother", "wife", "daughter", "sister")]
        for anchor, mention, pattern in self.found:
            self.assertNotIn(anchor, names)
            self.assertIn(mention, names)
            self.assertLessEqual(min(abs(anchor - w) for w in words), 3)
            self.assertTrue(0 < abs(mention - anchor) <= 8)
            self.assertEqual(len(pattern), 32)
        self.assertLessEqual(max(sum(s[0] == a for s in self.found) for a in {s[0] for s in self.found}), 4)

    def test_pattern_ignores_names(self):
        renamed = make_story(TEXT.replace("[Ava]", "[Zoe]"), {"Zoe": "female", **{k: v for k, v in GENDERS.items()
                                                                                  if k != "Ava"}}, ("Zoe", "Dora"))
        self.assertEqual(X.sites(renamed.tokens, renamed.mention_positions), self.found)

    def test_truncation(self):
        tokens, positions = ["sister", "[A]"] * 400, tuple(range(1, 800, 2))
        found, truncated = X._sites(tokens, positions)
        self.assertEqual((len(found), truncated), (X.MAX_SITES, True))

    def test_classes(self):
        tokens = ["a"] * 20
        self.assertEqual([X.site_class(tokens, 9, 9 + d) for d in (1, 2, 3, 4, 5, 8, 9, -1, -8)],
                         [8, 10, 12, 12, 14, 14, None, 0, 6])
        tokens[10] = "."
        self.assertEqual(X.site_class(tokens, 9, 12), 13)
        self.assertEqual(X.site_class(tokens, 10, 12), 10)
        classes = X.site_classes(self.story.tokens, self.story.mention_positions)
        self.assertEqual([c[:2] for c in classes], [s[:2] for s in self.found])
        self.assertTrue(all(0 <= c[2] < 16 for c in classes))


class Reading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = reader()
        cls.plain = cls.reader.read(*ARGS)
        cls.cap = X.capture(cls.reader, *ARGS)
        story = make_story(*ARGS)
        with torch.inference_mode():
            cls.state = cls.reader.model(data.collate([story], cls.reader.vocabulary))["state"]
        raw = cls.cap.raw_tensor()
        patterns = [s[2] for s in cls.cap.sites]
        cls.site = next(s for s in cls.cap.sites if patterns.count(s[2]) == 1 and 0.05 < float(raw[0, 0, s[0], s[1]]) < 0.7)
        cls.w = float(raw[0, 0, cls.site[0], cls.site[1]])
        cls.key = key(cls.site[2])
        cls.up = tuple(torch.sigmoid(torch.tensor(math.log(cls.w / (1 - cls.w)) + d, dtype=torch.float64)).item()
                       for d in (0.5, 0.9))

    def both(self, raw_request, **options):
        """Live hook and replay must agree on the record and on the trace."""
        live, live_trace = X.read(self.reader, *ARGS, raw_request, **options)
        again, trace = X.replay(self.reader, self.cap, raw_request, **options)
        self.assertEqual(canonical(live), canonical(again))
        self.assertEqual(json.dumps(live_trace), json.dumps(trace))
        json.dumps(trace, allow_nan=False)
        return live, trace

    def weights(self, raw_request, **options):
        """world_edge_weight of a live pass."""
        seen, original = {}, X._point

        def spy(model, psi, batch, weights):
            seen.setdefault("weights", weights.clone())
            return original(model, psi, batch, weights)
        with mock.patch.object(X, "_point", spy):
            _, trace = X.read(self.reader, *ARGS, raw_request, **options)
        self.assertNotEqual(trace["status"], "rejected")
        return seen["weights"]

    def rejected(self, raw_request, **options):
        for call in (lambda: X.read(self.reader, *ARGS, raw_request, **options),
                     lambda: X.replay(self.reader, self.cap, raw_request, **options)):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                record, trace = call()
            self.assertEqual(canonical(record), canonical(self.plain))
            self.assertEqual(trace["status"], "rejected")
            self.assertIn(trace["reason"], err.getvalue())
            self.assertFalse(any(name in err.getvalue() for name in GENDERS))
        return trace["reason"]

    def test_capture_equals_the_unmodified_model(self):
        self.assertEqual(canonical(self.cap.record), canonical(self.plain))
        self.assertTrue(X._same_bits(X._masked(self.cap.raw_tensor(), self.cap.valid), self.state["world_edge_weight"]))
        self.assertEqual(self.cap.psi, X._bytes(self.state["psi"]))
        self.assertTrue(self.plain["events"])

    def test_paths_that_must_not_change_anything(self):
        cases = {"observe": observe(self.key), "empty": request("E", self.key, ()), "one root": request("E", self.key, (0.8,)),
                 "conflict": request("E", self.key, self.up, conflict=True),
                 "no ticket": request("E", self.key, self.up, permitted=False),
                 "suspended": request("E", self.key, self.up, suspended=True),
                 "wrong scope": request("E", self.key, self.up, scope="another/scope"),
                 "other pattern": request("E", key("0" * 32), self.up),
                 "revoked": request("E", self.key, self.up, revoked=["r0"]),
                 "D empty": request("D", self.key, ()), "D one root": request("D", self.key, (0.8,)),
                 "D wrong scope": request("D", self.key, self.up, scope="another/scope"),
                 "D conflict": request("D", self.key, self.up, conflict=True),
                 "D opposed": request("D", self.key, (self.w / 2, self.up[0])),
                 "E opposed": request("E", self.key, (self.w / 2, self.up[0]))}
        for name, raw_request in cases.items():
            with self.subTest(name):
                record, trace = self.both(raw_request)
                self.assertEqual(canonical(record), canonical(self.plain))
                self.assertEqual((trace["cells_changed"], trace["first_difference"], trace["max_pointer_shift"]), (0, None, 0.0))
                self.assertTrue(X._same_bits(self.weights(raw_request), self.state["world_edge_weight"]))

    def test_each_arm_changes_exactly_the_listed_cell(self):
        for direction in ("anchor_to_mention", "mention_to_anchor"):
            k = {**self.key, "direction": direction}
            i, j = self.site[:2] if direction == "anchor_to_mention" else self.site[1::-1]
            before = float(self.cap.raw_tensor()[0, 0, i, j])
            odds = X.contract.log_odds(before)
            support = tuple(1 / (1 + math.exp(-(odds + d))) for d in (0.5, 0.9))
            for mode in ("E", "probe", "D"):
                with self.subTest(mode=mode, direction=direction):
                    options = {"allow_probe": mode == "probe"}
                    raw_request = request(mode, k, support)
                    _, trace = self.both(raw_request, **options)
                    self.assertEqual((trace["cells_changed"], len(trace["cells"])), (1, 1))
                    world, row, col, was, now, reason, gap, delta = trace["cells"][0]
                    self.assertEqual((world, row, col, was, reason), (0, i, j, before, "shifted"))
                    expected = 0.20 if mode == "D" else 0.20 * 0.5 * math.tanh(0.7)
                    self.assertAlmostEqual(delta, expected, places=9)
                    self.assertAlmostEqual(gap, 0.7, places=9)
                    self.assertAlmostEqual(X.contract.log_odds(now) - odds, expected, places=5)
                    different = (self.weights(raw_request, **options) != self.state["world_edge_weight"]).nonzero().tolist()
                    self.assertEqual(different, [[0, 0, i, j]])
                    self.assertGreater(trace["max_pointer_shift"], 0.0)
                    self.assertEqual(trace["first_difference"], "pointer_scores")
                    self.assertTrue(trace["psi_identical"])

    def test_repeated_replays_are_identical(self):
        count = 300 if OPTIONS.checkpoint else 1000
        start, first = time.perf_counter(), None
        digest = self.cap.raw_sha256
        for n in range(count):
            record, trace = X.replay(self.reader, self.cap, request("E", self.key, self.up))
            now = hashlib.sha256(canonical([record, trace])).hexdigest()
            first = first or now
            self.assertEqual(now, first)
        self.assertEqual(hashlib.sha256(self.cap.raw).hexdigest(), digest)
        print(f"\n{count} replays: {(time.perf_counter() - start) / count * 1000:.2f} ms each", flush=True)

    def test_the_substrate_does_not_run_in_a_replay(self):
        with mock.patch.object(X, "_experience_forward", side_effect=AssertionError), mock.patch.object(
                type(self.reader.model.substrate), "forward", side_effect=AssertionError):
            _, trace = X.replay(self.reader, self.cap, request("E", self.key, self.up))
        self.assertEqual(trace["status"], "applied")

    def test_an_altered_capture_stops(self):
        raw = bytearray(self.cap.raw)
        raw[100] ^= 1
        with self.assertRaises(X.CaptureError):
            X.replay(self.reader, replace(self.cap, raw=bytes(raw)), observe(self.key))
        with self.assertRaises(X.CaptureError):
            X.replay(self.reader, replace(self.cap, checkpoint_sha256="x"), observe(self.key))

    def test_bad_requests_return_the_reference(self):
        good = request("E", self.key, self.up)
        snapshot = good["snapshot"]
        event = snapshot["events"][0]
        broken = [None, 7, [], {}, {**good, "extra": 1}, {k: v for k, v in good.items() if k != "suspended"},
                  {**good, "contract": "brain01.geometry/1"}, {**good, "mode": "apply"}, {**good, "mode": ["E"]},
                  {**good, "scope": ""}, {**good, "suspended": 0}, {**good, "key": {**self.key, "world": 8}},
                  {**good, "key": {**self.key, "direction": "up"}}, {**good, "key": {**self.key, "world": True}},
                  {**good, "ticket": {**good["ticket"], "exposed": 1.5}}, {**good, "ticket": {"status": "permitted"}},
                  {**good, "snapshot": {**snapshot, "digest": "0" * 64}}, {**good, "snapshot": {**snapshot, "cutoff": 8}},
                  {**good, "snapshot": {**snapshot, "events": [event, {**event, "raw": 0.5}]}},
                  {**good, "snapshot": {**snapshot, "events": [{**event, "raw": float("nan")}]}},
                  {**good, "snapshot": {**snapshot, "events": [{**event, "raw": "0.5"}]}},
                  {**good, "snapshot": {**snapshot, "events": [{**event, "commit": "1"}]}},
                  {**good, "snapshot": {**snapshot, "donor_ids": [["p0"]]}}, {**good, "snapshot": None}]
        for n, raw_request in enumerate(broken):
            with self.subTest(n):
                self.rejected(copy.deepcopy(raw_request))

    def test_probe_and_f_are_closed_by_default(self):
        self.assertIn("mode", self.rejected(request("probe", self.key, self.up)))
        with contextlib.redirect_stderr(io.StringIO()):
            record, trace = X.read(self.reader, *ARGS, {"mode": "F", "deltas": []}, allow_probe=True)
        self.assertEqual((canonical(record), trace["status"]), (canonical(self.plain), "rejected"))
        ticketed = {**request("probe", self.key, self.up), "ticket": request("E", self.key, self.up)["ticket"]}
        self.rejected(ticketed, allow_probe=True)

    def test_refused_input_raises_as_without_the_hook(self):
        with self.assertRaises(UnsupportedInputError):
            X.read(self.reader, TEXT, {"Ava": "female"}, ("Ava", "Dora"), "s", observe(self.key))

    def test_other_kernel_is_refused(self):
        with mock.patch.object(self.reader.model.substrate, "kernel", "geometry"):
            expected = self.reader.read(*ARGS)
            with contextlib.redirect_stderr(io.StringIO()):
                record, trace = X.read(self.reader, *ARGS, observe(self.key))
            self.assertEqual((canonical(record), trace["status"]), (canonical(expected), "rejected"))
            with self.assertRaises(ValueError):
                X.capture(self.reader, *ARGS)

    def test_f_equals_the_scalar_rule_and_refuses_bad_rows(self):
        raw = self.cap.raw_tensor()
        rows = [[w, *(cell if way else cell[::-1]), 0.2 if (a + m + w) % 2 else -0.13]
                for a, m, _ in self.cap.sites for w in (0, 4) for way in (0, 1) for cell in ((a, m),)]
        record, trace = X.replay(self.reader, self.cap, {"mode": "F", "deltas": rows})
        self.assertEqual((trace["status"], trace["cells_projected"]), ("applied", len(rows)))
        for (w, i, j, d), cell in zip(rows, trace["cells"]):
            before = float(raw[0, w, i, j])
            self.assertEqual(cell[:4], [w, i, j, before])
            if 0 < before < 1:
                z = X.contract.log_odds(before) + d
                after = 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
                self.assertAlmostEqual(cell[4], after, delta=1.2e-7 * after)
            else:
                self.assertEqual(cell[4:6], [before, "boundary"])
        with torch.inference_mode():
            moved, _ = X._delta_arm(raw, self.cap.valid, rows)
        listed = {(0, *c[:3]) for c in trace["cells"] if c[3] != c[4]}
        self.assertEqual({tuple(c) for c in (moved != self.cap.raw_tensor()).nonzero().tolist()}, listed)
        again = X.replay(self.reader, self.cap, {"mode": "F", "deltas": torch.tensor(rows, dtype=torch.float64)})
        self.assertEqual(json.dumps([record, trace]), json.dumps(again))
        empty, none = X.replay(self.reader, self.cap, {"mode": "F", "deltas": []})
        self.assertEqual((canonical(empty), none["cells_changed"]), (canonical(self.plain), 0))
        untouched = X.replay(self.reader, self.cap, {"mode": "F", "deltas": [[0, 5, 5, 0.1], [1, 2, 3, 0.0]]})
        self.assertEqual((canonical(untouched[0]), [c[5] for c in untouched[1]["cells"]]),
                         (canonical(self.plain), ["invalid_position", "zero_delta"]))
        for bad in ([[0, 1, 2, 0.2001]], [[0, 1, 2, 0.1], [0, 1, 2, 0.1]], [[8, 1, 2, 0.1]], [[0, -1, 2, 0.1]],
                    [[0, 1.5, 2, 0.1]], [[0, 1, 2]], [[0, 1, 2, float("nan")]], "x", None, [[0, 1, 9999, 0.1]]):
            with contextlib.redirect_stderr(io.StringIO()):
                record, trace = X.replay(self.reader, self.cap, {"mode": "F", "deltas": bad})
            self.assertEqual((canonical(record), trace["status"]), (canonical(self.plain), "rejected"), str(bad))

    def test_bindings_agree_with_the_record(self):
        _, trace = self.both(observe(self.key))
        story = make_story(*ARGS)
        entity_at = dict(zip(story.mention_positions, story.mention_entities))
        self.assertEqual(len(trace["bindings"]), len(self.plain["events"]))
        raw = self.cap.raw_tensor()
        for binding, event in zip(trace["bindings"], self.plain["events"]):
            self.assertEqual((story.names[binding["source"]], story.names[binding["target"]], binding["relation"]),
                             (event["source"], event["target"], event["relation"]))
            self.assertEqual((binding["anchor"], binding["score_margin"]), (event["anchor"]["position"], event["score_margin"]))
            self.assertEqual(entity_at[binding["source_mention"]], binding["source"])
            self.assertEqual(entity_at[binding["target_mention"]], binding["target"])
            self.assertIn(binding["slot"], (0, 1))
            self.assertEqual(binding["weights"]["source"][0][4], float(raw[0, 4, binding["anchor"], binding["source_mention"]]))
            self.assertEqual(binding["weights"]["target"][1][0], float(raw[0, 0, binding["target_mention"], binding["anchor"]]))
            if binding["source_top2"][0][0] == binding["source"]:
                gap = binding["source_top2"][0][1] - binding["source_top2"][1][1]
                self.assertAlmostEqual(binding["margin"][0], gap, places=4)
        text = json.dumps(trace)
        self.assertFalse(any(name in text for name in GENDERS))


class Program(unittest.TestCase):
    """Refusals that the reader program answers before any model is loaded."""

    def setUp(self):
        if OPTIONS.home is None:
            self.skipTest("needs --home")

    def ask(self, experience_, task="kinship_text"):
        body = {"schema": "novoxpert.reader.request/1", "task": task,
                "region": {"text": TEXT, "source": "s", "start": 0, "end": len(TEXT)},
                "context": {"genders": GENDERS, "question": ["Ava", "Dora"], "experience": experience_}}
        done = subprocess.run([sys.executable, "-B", str(OPTIONS.home / "ergt_reader.py")], input=json.dumps(body).encode(),
                              capture_output=True, timeout=60)
        return json.loads(done.stdout)

    def test_only_three_modes(self):
        k = key("0" * 32)
        for bad in (request("probe", k), {"mode": "F", "deltas": []}, {"mode": "apply"}, {"mode": "off"}, {}, None, "E",
                    {"mode": ["E"]}):
            answer = self.ask(bad)
            self.assertEqual((answer["status"], answer["reason"]), ("invalid_request", "experience_mode"))
        self.assertEqual(self.ask(observe(k), "a3_problem_text")["status"], "invalid_request")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kit", type=Path)
    parser.add_argument("--home", type=Path)
    parser.add_argument("--checkpoint", action="store_true")
    parser.parse_args(namespace=OPTIONS)
    loader = unittest.TestLoader()
    suite = unittest.TestSuite([loader.loadTestsFromModule(sys.modules["__main__"])])
    if OPTIONS.kit:
        for name in ("parent/reference/test_contract.py", "tests/test_guarded.py"):
            path = OPTIONS.kit / name
            spec = X.importlib.util.spec_from_file_location(path.stem, path)
            module = X.importlib.util.module_from_spec(spec)
            sys.modules[path.stem] = module
            spec.loader.exec_module(module)
            suite.addTests(loader.loadTestsFromModule(module))
    began = time.perf_counter()
    passed = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite).wasSuccessful()
    print(f"model: {'checkpoint' if OPTIONS.checkpoint else 'random weights'}, {time.perf_counter() - began:.1f} s")
    raise SystemExit(0 if passed else 1)
