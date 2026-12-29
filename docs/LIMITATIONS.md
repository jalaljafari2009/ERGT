# Limitations and known failure modes

**Input scope.** `A3Reader` accepts the A3 grammar and `NT3Reader` accepts kinship stories with bracketed names and given genders. Other input raises `UnsupportedInputError`. Passing the format check does not mean the text is close to the training data.

**Supervision.** The event reader is trained with labelled facts: anchors, endpoints, relations and costs. Training from answer labels alone is not supported.

**Hand-set structure.** Event endpoints are the immediate neighbours of the anchor. Symbol identity is exact. The dyadic mesh and the assignment of worlds to roles are fixed. These are design choices, not structures that the model discovered.

**What the graph does.** On A3 an event needs a connection between its endpoints in the closed graph. With default settings the fixed mesh connects every pair of valid tokens, so this gate rejects nothing; presence, relation class and the open flag decide. The learned edge weights do not change an A3 decision in ERGT ([handbook, chapter 7](handbook/07-closure.md)). In ERGT + neighbour transport the edge weights also carry values in the field update, and in NT3 the relation reader uses them directly.

**Errors.** On branching graphs outside the training distribution, a misread transmission can produce a wrong answer instead of an abstention.

**Abstention.** Unsupported A3 rows have different cost tokens from supported ones, because of how the generator works. Correct abstention on those rows is therefore weak evidence of general abstention. Editing one fact of a supported problem is a better check.

**No path witness.** The solver returns costs and a choice. It does not return the winning path.

**Scores are not probabilities.** `presence` and `score_margin` are model scores and have not been calibrated.

**Cost.** Memory grows with the square of the length, because every token pair is measured. Time grows at least with the square; one step, the boundary deficit, multiplies two `T × T` matrices and is cubic. Restricting transport does not make ERGT cheaper, since the graph is still built. The frontier closure saves time but not memory, and the growth with length stays the same.

**Numerical reproducibility.** Identical bytes were checked only on one CPU and one PyTorch version. Other hardware or versions may differ in the last bits.

**Input contract.** `raw_input_contract` must be given when a model is built directly from `ERGT43Config`. Without it the constructor stops with an `AttributeError`, because the default it names does not exist. The readers and the training programs always pass a contract. The core files are kept byte for byte as they were for the published results, so this is documented and not changed.

**The `wrong` count in NT3 training summaries.** `summarise` in `src/ergt/nt3/train.py` computes `wrong = n - correct - abstain`. In a group that contains questions without a determined answer, a correct abstention is already part of `correct`, so it is subtracted twice. The count is then too low and can be negative. The other fields and the rows are not affected. The file stays unchanged because older experiment records refer to its exact bytes. Count wrong answers from the rows instead: a row is wrong when it has an answer and `correct` is false. Found by [@NasibehAramideh](https://github.com/NasibehAramideh) during the first pipeline test of the open reader ([NovoXpertAGI #43](https://github.com/jalaljafari2009/NovoXpertAGI/issues/43)).
