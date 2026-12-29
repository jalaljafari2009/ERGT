"""Generate the review document from the actual tiny run and row-level predictions."""
import csv
import json
from collections import Counter
from statistics import mean
from ergt.nt3 import kinship, data, generator as g, templates as t


def counts(expected, predictions):
    truth = {row["id"]:row for row in expected}
    if len(truth)!=len(expected):
        raise ValueError("Duplicate reference id")
    seen = set()
    by_k = {}
    for row in predictions:
        key = row["id"]
        if key in seen or key not in truth:
            raise ValueError(key)
        seen.add(key)
        ref = truth[key]
        if (ref["target_text"],ref["answerable"],ref["k"]) != (row["target"],row["answerable"],row["hops"]):
            raise ValueError("Reference mismatch")
        c = by_k.setdefault(int(ref["k"]),Counter())
        if row["status"] in ("no_path","tie") and not row["prediction"]:
            c["abstain"] += 1
        elif row["status"]=="answered" and row["prediction"] in kinship.LEXICON:
            c["right" if ref["answerable"]=="1" and row["prediction"]==ref["target_text"] else "wrong"] += 1
        else:
            c["missing"] += 1
    for key in truth.keys()-seen:
        by_k.setdefault(int(truth[key]["k"]),Counter())["missing"] += 1
    if sum(c["right"]+c["wrong"]+c["abstain"]+c["missing"] for c in by_k.values()) != len(truth):
        raise ValueError("Row accounting mismatch")
    return by_k


def report(out,run_dir,run,env,marks,samples):
    lines = ["# NovoXpertAGI #43 / ERGT Open Reader — Tiny only", "",
             "Seed 21101, ergt_identity, 20 steps, batch 4, 200 training rows.",
             "Smoke test only. No final panels, full training or claim of generalization.",
             "Original synthetic frames drafted with OpenAI Codex. No CLUTRR stories or templates used.",
             "", "## Runtime", "",
             f"Python {env['python']}, PyTorch {env['torch']}, CUDA {env['cuda']}, {run['parameters']:,} parameters.",
             f"Free disk before run {env['disk_free_bytes']/2**30:.2f} GiB."]
    if samples:
        lines += [f"GPU {env['gpu']}, {env['gpu_bytes']/2**30:.1f} GiB. Device-wide samples {len(samples)}.",
                  f"Mean utilization {mean(x[0] for x in samples):.1f}%, max {max(x[0] for x in samples)}%, "
                  f"peak sampled memory {max(x[1] for x in samples)} MiB."]
    else:
        lines += ["CPU diagnostic only. GPU, utilization and VRAM unavailable. GPU review still required."]
    start,ten,end,val,d1,d4 = marks.values()
    lines += ["", "Elapsed seconds from subprocess output boundaries, including overhead.",
              f"- Initialization {start:.3f}",
              f"- Steps 1–10 {ten-start:.3f}, steps 11–20 {end-ten:.3f}, mean {(end-start)/20:.4f} s/step",
              f"- Save, development panel generation and validation {val-end:.3f}",
              f"- dev_t1 {d1-val:.3f}, dev_t4 {d4-d1:.3f}",
              f"- Subprocess total {json.loads((out/'timings.json').read_bytes())['elapsed']:.3f}",
              "", "## Dataset", "",
              "10,002 train, 600 validation. Six training shapes, separate validation and A wording, two unseen B shapes.",
              "All rows checked for direction, names, lengths, proof, target and template membership.",
              "Four input files and vector file checked against SHA-256. See sha256.json.",
              "", "| Key | Train | Validation | A | B (primary) |","|---|---:|---:|---:|---:|"]
    import build
    pools = build.pools()
    for key in sorted(pools["train"]):
        lines.append("| "+key.replace("|"," / ")+" | "+" | ".join(str(len(pools[s][key]))
                     for s in ("train","validation","test_a","test_b"))+" |")
    train = data.read_rows("train")
    lines += ["","## Twenty training sentences",""]
    examples = {}
    for row in train:
        for text in t.SENTENCE_SPLIT.split(row["story"]):
            examples.setdefault(data.story_templates(text)[0],text)
        if len(examples)>=20:
            break
    lines.extend(f"{i}. {s}" for i,s in enumerate(list(examples.values())[:20],1))
    lines += ["","## Complete examples (training)",""]
    for row in train[:3]:
        lines += [f"**k={row['k']}** {row['story']}", "",
                  f"Query {row['query']}. The second person is the first person's {row['target_text']}.",
                  "", "Proof `"+row["proof_state"]+"`",""]
    lines += ["## Diagnostic results","",
              "For removed links every answer is wrong. Correct behavior means abstaining there.",
              "Missing rows or malformed predictions count against the denominator.",
              "", "| Set | k | N | Right answers | Wrong | Abstain | Missing | Correct behavior / N |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for split in ("validation","dev_t1","dev_t4"):
        if split == "validation":
            full = data.read_rows(split)
            expected = full[::max(1,len(full)//40)][:40]
        else:
            expected = t.read_csv(g.panel_path(split))
        stats = counts(expected,t.read_csv(run_dir/"eval"/split/"rows.csv"))
        if any(c["missing"] for c in stats.values()):
            raise ValueError("Incomplete Tiny output on "+split)
        for length,c in sorted(stats.items()):
            n = sum(c.values())
            good = c["abstain" if split=="dev_t4" else "right"]
            lines.append(f"| {split} | {length} | {n} | {c['right']} | {c['wrong']} | {c['abstain']} | "
                         f"{c['missing']} | {good}/{n} ({100*good/n:.1f}%) |")
    warnings = [s for s in (out/"tiny.log").read_text(encoding="utf-8").splitlines()
                if any(w in s.lower() for w in ("warning","out of gpu","error","failed"))]
    lines += ["","## Warnings and limitations","",
              "Upstream wrong counts can double-subtract correct abstentions on removed links. "
              "Counts here use individual statuses. See original logs for the unmodified outputs.",
              "Validation is sampled by stride. Tiny scores are diagnostic only.",
              *warnings, "", "Tiny checkpoint SHA-256 `"+run["checkpoint_sha256"]+"`.",
              "", "Tiny only. The separate GPU launcher permits seed 21101 after verification."]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
