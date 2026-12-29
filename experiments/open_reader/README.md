# T42 Open Reader · revised dataset

[Issue #43](https://github.com/jalaljafari2009/NovoXpertAGI/issues/43) · NasibehAramideh · ERGT base `2521e53d143b6b25aabc5fa017c09344e0c857ac`. This experiment tests how well the existing relation reader handles new wording and new grammatical constructions. It keeps the original architecture, training recipe, evaluation code and historical records intact.

## Dataset

| Split | Shapes | Frames per feasible key | Instantiated patterns | Purpose |
| --- | ---: | ---: | ---: | --- |
| Training | 6 | 68 | 2,040 | Optimize on stories of length 2, 3 and 4 |
| Validation | 6 | 12 | 360 | Separate development wording |
| A | 6 | 12 | 360 | Familiar shapes with different words |
| B | 2 | 12 | 360 | Primary structural generalization test |

The 16 stated relations and two source genders yield 30 feasible keys because the upstream family model only generates opposite-gender spouses. [patterns.json](patterns.json) records each key separately with realized training frequencies. Counts refer to actual frames before name substitution. The generator uses 120 male and 118 female first names as synthetic identifiers. Names may recur across splits. Gender symbols and randomized identity encoding remain upstream defaults.

The six training constructions are possessive pronouns, possessive names with a relative in apposition, named relatives, copular descriptions, relative names followed by an appositive and delayed names with intervening descriptions. A retains these constructions. B uses a fronted definite kinship phrase and a construction that places the relationship after both names. Validation never uses B. The lexicon and much of the vocabulary are shared by design. This controlled English grammar cannot establish generalization to unrestricted natural language.

[frames.json](frames.json) contains the original English drafts. The independent recognizers in [language.py](language.py) recover source, target, word and shape from the rendered sentence. Checks cover swapped order, pronouns, article, endpoint gender, unique kinship word and template membership. The upstream `_checked` is also applied to the two compatible shapes. All masked sentence forms must be disjoint across splits. Codex reviewed the frames and expanded them mechanically. The author reviewed the draft and supplied edits to items 80, 93–98 and 103. See the [numbered list](Frame_review.md) and [change record](REVIEW_CHANGES.md). Personal final inspection remains open for all 104 items. The independent grammar checks the two exact slots and all eight structures. Each reversed frame is tested with two female siblings to remove gender as a clue. Every A frame contains new wording relative to training frames of its own shape. For B, items 93–98 use “The R of A is B, who …” and 99–104 encode the asserted relationship. The checker handles this finite grammar only.

The builder uses Generator.story, build_family and the upstream solver. For each length, indices divisible by 10 use a second sampler over a pedigree with independent ancestors on both sides. This yields 1,002 training and 60 validation stories on that pedigree. Other rows use ordinary build_family paths. The per-story check compares every person’s gender, proof step and endpoint answer to the source family. A separate graph search reconstructs each two-sided path from labels without access to sampled node IDs. The pedigree has fixed topology, so these rows test consistency under bilateral ancestry and have limited family diversity. A seeded shuffled deck balances the two legal ways to state an edge and cycles through wording before repetition. There are 3,334 training and 200 validation stories per length (10,002 and 600). Training order interleaves lengths. Validation groups lengths so the Tiny stride of 15 covers all three. Seeds are 42101 and 42203, respectively.

## Rule audit and the candidate-count discrepancy

[logic.py](logic.py) enumerates every connected triple of distinct endpoints, retaining cases where the endpoints have no relation word. Twelve one-sided families from seed 42000 give 32 single-valued candidates. Two spouse cancellations are omitted before testing. In a simple forward path, deriving a child-in-law ends with a spouse link. Immediately moving to that spouse again revisits a person. The inverse traversal has the same issue. The two types are `in-law + SO` and `SO + inv-in-law`. This is a representation choice, not a claim that these identities are false.

The first smoke draft had already omitted two of the four ambiguous rules and included the two cancellations. Thus its 30 entries differ from the 30 candidates tested here. The revision checks all four requested counterexamples explicitly. Married-in people in the stress pedigree have independent parents, siblings, grandparents, aunts and uncles. In both orientations take an aunt or grandparent from one side, pass through the child, then choose an uncle or grandparent from the other side. The following four combinations fail to determine the endpoints.

| First | Second | Rejected conclusion |
| --- | --- | --- |
| niece/nephew | aunt/uncle | sibling |
| niece/nephew | grandparent | parent |
| grandchild | grandparent | spouse |
| grandchild | aunt/uncle | child |

The 26 retained rules must each have a witness and no contrary or undefined result across the tested pedigrees. They assume distinct endpoints, monogamous parents, full siblings and a shared set of children for each couple. This is a finite regression check under those assumptions. It does not cover arbitrary family structures.

Each proof contains binary steps over indexed entities. A contiguous chart alternates split preference by row index. On a four-link path through two parents, their two children and a spouse, an auxiliary proof also establishes the parents' spouse relation through their child's spouse. It uses both directions of stated edges. A second derivation confirms the query. Every premise must already be a stated fact, an inverse or a justified result. Each step is checked against the underlying family during construction. The complete training proof table, generator rules and saved Tiny checkpoint must match all 26 entries exactly.

## Reproduce

Use a fresh directory outside Git. Run these commands from the ERGT root with Python 3.10+ and a compatible PyTorch build. The original editable install and 41 upstream tests run before staging. For the CPU diagnostic, Python 3.14.11, NumPy 2.6.0 and PyTorch 2.16.0+cpu were used. No NVIDIA device or CUDA runtime was available locally.

```bash
export ERGT_HOME="$(mktemp -d)"
python -m pip install -e .
python -m unittest discover -s tests
python experiments/open_reader/sources.py
python experiments/open_reader/build.py
curl -fL https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip -o "$ERGT_HOME/glove.6B.zip"
python experiments/open_reader/vec.py "$ERGT_HOME/glove.6B.zip"
python experiments/open_reader/bundle.py "$ERGT_HOME/colab"
python experiments/open_reader/stage.py --cpu-smoke
```

The last line is an explicit CPU-only diagnostic. For CUDA Tiny omit the flag. Use a separate ERGT_HOME per attempt. Run bundle.py in a Git clone with the pinned upstream object. The data builder emits four files under nt3/data/nt3 and an independent frequency report at nt3/data/patterns.json. The training and validation CSVs use the field order returned by Generator.story. [sha256.json](sha256.json) pins the four files and the first 50,000 lines of Stanford GloVe 6B 100d stored as float32. Archive digest and seeds are in [config.json](config.json). Rebuilding the same PyTorch file bytes may require the same PyTorch version, OS and basename. Use the verified prepared file if a different serializer produces different bytes.

stage.py verifies the five inputs and copies ERGT into ERGT_HOME/reader_src. Only the expected training, validation and vector hashes are substituted there. This preserves the exact 55 reference blobs checked upstream. Tests and the Tiny subprocess use the staged tree on PYTHONPATH. The unmodified training command is

```bash
ERGT_NT_TINY=1 python -m ergt.nt3.run_all --models ergt_identity --seeds 21101
```

## Single-seed Colab workflow

Upload T42_R3_21101.ipynb to a CUDA runtime (prefer A100 when available), run the cell and supply T42_R3_inputs.zip. The launcher verifies the upload and the [source manifest](sources.json), records device and runtime versions, runs the upstream and dataset suites and repeats Tiny on GPU. It then removes ERGT_NT_TINY and uses the staged PYTHONPATH for seed.py. The launcher refuses to use a CPU or a prior final directory. It checks the shipped protocol, Tiny completion, input digests, rule equality, device, recipe and seed. The only full command is

```bash
python -m ergt.nt3.run_all --models ergt_identity --seeds 21101 --device cuda
```

No parameters are tuned. Batch 32, warm-up 500, 16,000 steps, learning rate 0.0025, physics weight 0.1, hidden size 96, maximum offset 384, anchor stencil reader. Upstream can increase gradient accumulation after a CUDA out-of-memory event. The launcher checks the 160 loss records, final run metadata, rule table and checkpoint SHA-256. The GPU monitor samples device-wide usage and memory about every ten seconds during the long run. A monitoring failure is logged separately.

Save T42_21101.pt privately and keep T42_SEED21101_REPORT.zip for review. The local Colab backup T42_21101_KEEP.zip contains **both** files. Do not post that backup. A failed run produces T42_R3_FAILED.zip while the session is alive. The temporary runtime does not survive disconnection. The upstream trainer writes a checkpoint after training and cannot resume a partial seed. This package never starts another seed or posts automatically.

## Scoring and final-panel holdout

The upstream [wrong-count issue](https://github.com/jalaljafari2009/ERGT/issues/2) affects removed links. Upstream subtracts correct abstentions twice, which can make the reported wrong count negative. Keep raw logs. report.counts indexes individual CSV rows by expected ID. Count a nonempty known answer as right only on an answerable story with a matching target. All other valid answers are wrong. Empty no_path or tie decisions are abstentions. Every evaluable row belongs to one category. Right + wrong + abstentions must equal the number evaluated. Missing IDs and malformed predictions are counted separately in the expected denominator and block acceptance. A Tiny out-of-memory recovery also blocks the full run. Reject duplicates, foreign IDs and inconsistent reference labels. Correct behavior is right answers on intact stories or abstentions on removed links. Report validation, dev_t1 and dev_t4 separately per length. The new development table is audit/DEVELOPMENT.md.

A and B are frozen specifications. [panels.py](panels.py) refuses to materialize them until all four eligible checkpoint files, run records and hashes are present. It pairs graphs, names and queries with the same seed 41001 and different wording. B is the default test pool, A is separate. No calls to final evaluation are made in this phase. Review development results for seed 21101 on #43 before continuing. Publish per-seed results, denominators, averages and worst seeds only after the agreed runs exist.

## R3 local evidence

41 upstream and 12 experiment tests passed. The independent search recovered matching paths in the two-sided pedigree for all 1,062 bilateral rows. The train and validation CSVs contain 1,368 and 261 distinct name-masked sentences respectively with no shared sentence. Some gender keys share wording after names are removed.

The [new CPU log](evidence/revision3-tiny.log) records seed 21101 for 20 Tiny steps in 101.370 seconds including initialization and evaluation. There were no OOM events. All 26 rules in [training proofs](evidence/revision3-rules.json) matched the saved Tiny checkpoint. See [the audit](evidence/revision3-audit.json) for timing, target frequencies, real generated examples and the CPU checkpoint digest. This run recorded 40 abstentions in validation, 9 on intact dev_t1 and 6 on removed-link dev_t4. No right answers, wrong answers or missing rows. The six dev_t4 abstentions were correct behavior. The original negative wrong aggregate remains visible in the log. No CUDA run or full result for this revision was available at submission.

## Earlier Phase 2 CPU evidence (before wording and bilateral sampler changes)

41 upstream and 9 experiment tests passed. The upstream formula suite emitted its scalar-conversion warning. The repeated CPU Tiny pipeline completed in 126.529 s. The 26 proof rules agreed across the builder, the trainer input and the saved checkpoint. The 20-step model abstained throughout (40 validation, 9 dev_t1, 6 dev_t4), as can happen in a smoke test. See [the CPU log](evidence/phase2-tiny.log) and [witness counts](evidence/rules.json). Treat the six removed-link abstentions as correct behavior. Full GPU training and scoring remain pending. These files refer to the prior revision only.

## Provenance and scope

The new code, synthetic frames, name lists and generated text are offered under the accompanying MIT license to the extent rights are held. OpenAI Codex assisted in drafting the sentences and implementation. No CLUTRR stories, patterns or checkpoints were consulted. Credit Sinha et al. (2019) for the existing relation vocabulary in ERGT. The MIT notice of Jalal Jafari remains with upstream code. See also THIRD_PARTY.md.

* [Stanford GloVe](https://github.com/stanfordnlp/GloVe#download-pre-trained-word-vectors), Pennington, Socher and Manning (2014). Pretrained vectors have a [PDDL dedication](https://opendatacommons.org/licenses/pddl/1-0/). The Apache license for the software is separate. The [archive digest](https://huggingface.co/stanfordnlp/glove/blob/main/glove.6B.zip) is pinned in config.json.
* [OpenAI terms](https://openai.com/policies/row-terms-of-use/) and [business terms](https://openai.com/policies/services-agreement/) address output rights, non-uniqueness and restrictions on competing models. The task is narrow family-edge classification. Account-specific terms and third-party rights require review before public weight release. No exclusive authorship or blanket permission for downstream uses is asserted.
* [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) and [NumPy](https://numpy.org/doc/stable/license.html) retain their notices. The installed torch wheel declares Apache-2.0, Apache with LLVM exception, BSD-2/3-Clause, BSL-1.0, ISC, MIT and Zlib. NumPy declares BSD-3-Clause, 0BSD, MIT and CC0. Local dependencies filelock, setuptools and pip declare MIT, typing_extensions PSF-2.0, fsspec, networkx, MarkupSafe, Jinja2, sympy and mpmath BSD family. Python has PSF terms. No interpreter, dependency wheels, drivers or Colab runtime are redistributed. Colab runtime versions and their terms may vary. Check the actual environment before publishing.
