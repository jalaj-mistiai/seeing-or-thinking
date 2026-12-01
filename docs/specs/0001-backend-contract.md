# Spec 0001 — Backend contract, registry, fake backend, harness

## Goal
A model-agnostic harness. The core talks only to a `VLMBackend` contract;
each model family is one adapter. This spec builds the contract and proves
it end to end with a fake backend. No real model, no GPU.

## Files
- src/vlmlab/types.py
- src/vlmlab/backends/__init__.py   (registry)
- src/vlmlab/backends/base.py
- src/vlmlab/backends/fake.py
- src/vlmlab/parsing.py             (shared MCQ answer parser)
- src/vlmlab/data.py                (load_samples from jsonl)
- src/vlmlab/runstore.py            (RunStore interface + LocalRunStore)
- src/vlmlab/harness.py
- tests/test_harness_fake.py, tests/test_parsing.py

## Types (dataclasses, fully type-hinted)
- Sample: id, media_path, media_kind ("image"|"video"), question,
  options (list[str]), gold (str, e.g. "A"), slice (str)
- GenConfig: max_new_tokens=64, temperature=0.0, fps=2.0, max_pixels=None,
  thinking=False, seed=0
- Result: sample_id, raw_text, answer (str|None), n_input_tokens,
  n_visual_tokens, n_output_tokens, t_proc, ttft, t_total, peak_mem_gb,
  extra (dict)

## VLMBackend (abstract)
- name: ClassVar[str]
- load(model_id: str, dtype: str, device: str) -> None
- prepare(sample, cfg) -> Any        # model-specific; measures t_proc
- generate(prepared, cfg) -> Result  # answer left as None; timing inside
- extract_answer(raw_text) -> str|None   # default: vlmlab.parsing.parse_mcq
- run_info() -> dict                 # backend name, model id, lib versions

## Registry
register (class decorator), get_backend(name) -> instance,
list_backends() -> list[str]. Unknown name -> clear ValueError.

## FakeBackend ("fake")
Answers "A" always, sleeps 10 ms in generate, fixed fake token counts,
t_proc/ttft/t_total > 0. Imports nothing model-specific.

## parsing.parse_mcq(text) -> str|None
Returns the option letter from text like "B", "B.", "(B)", "**B**",
"The answer is B". Strips <think>...</think> first. None if not found.

## RunStore
Interface: start_run(meta) -> run_id, write_prediction(sample, result),
finish_run(metrics). LocalRunStore(root="runs") writes
runs/<run_id>/{run_info.json, predictions.jsonl, results.csv, metrics.json}.
run_id = "<YYYYmmdd-HHMMSS>_<backend name>". (Spec 0002 extends this.)

## harness.run(samples, backend, cfg, store, warmup=2) -> dict
1. Warm-up: prepare+generate on the first `warmup` samples, discard results.
2. For every sample: prepare -> generate -> answer = backend.extract_answer
   -> correct = (answer == sample.gold) -> store.write_prediction.
3. metrics = {n, accuracy, mean t_total}; store.finish_run(metrics); return it.
The harness imports nothing from transformers/vllm/torch.

## Acceptance criteria
- tests/test_harness_fake.py: 5 samples (2 with gold "A"), FakeBackend,
  LocalRunStore in tmp_path -> results.csv has 5 rows, accuracy == 0.4,
  run_info.json and metrics.json exist.
- tests/test_parsing.py covers the formats above, including a <think> block
  and a no-answer case.
- `grep -rE "transformers|vllm|torch" src/vlmlab --include=*.py`
  matches nothing outside src/vlmlab/backends/ (and fake.py has none).
- ruff check, ruff format --check and pytest all pass.

## Out of scope
Real models, CLI, GCS sync, dataset versioning (spec 0002), Qwen (spec 0003).

## Decisions (v2, answers to the stage-2 review)
a. Rows carry `run_id` only. Full metadata lives once in run_info.json.
b. Scoring stays in the harness: `write_prediction(sample, result, correct: bool)`.
   The store writes it and never recomputes it.
c. Replace the grep check with a test: in a subprocess, `import vlmlab.harness,
   vlmlab.runstore, vlmlab.data, vlmlab.parsing, vlmlab.backends.fake`, then assert
   none of torch / transformers / vllm is in sys.modules. Comments may mention them.
d. The harness calls `store.start_run(meta)` first. meta = {backend: backend.run_info(),
   gen_config: asdict(cfg), n_samples, warmup, dataset: optional str param}.
   The store writes meta as run_info.json.
e. `load()` is the caller's job, before harness.run. The base class stores
   `self.model_id` in load(); run_info() raises RuntimeError if not loaded.
   FakeBackend.load accepts any id (default "fake").
f. Add `Prepared` to types.py: sample_id, payload (Any), t_proc, n_input_tokens,
   n_visual_tokens. prepare() returns Prepared; generate() copies these into Result.
g. Lazy registry in backends/__init__.py: `_BACKENDS = {"fake": "vlmlab.backends.fake:FakeBackend"}`.
   get_backend(name) imports on demand; list_backends() returns the keys.
   Adding a model = one file + one line in this map. No decorator.
h. metrics.json = {n, n_correct, accuracy, mean_t_total}. A None answer counts as wrong.
   predictions.jsonl = full record (all Sample + Result fields, correct, run_id).
   results.csv = flat: run_id, sample_id, slice, gold, answer, correct, n_input_tokens,
   n_visual_tokens, n_output_tokens, t_proc, ttft, t_total, peak_mem_gb (no raw_text).
i. Signature: `extract_answer(raw_text, options)` -> parse_mcq(text, valid_letters),
   where valid = the first len(options) letters. Order:
   (1) remove complete <think>...</think>; if an unclosed <think> remains -> None;
   (2) "answer is X" / "Answer: X" -> take the LAST such match;
   (3) the whole reply is one valid letter, with optional ( ) . : ** -> that letter;
   (4) otherwise None. A bare leading word like "A man..." or "I think..." -> None.
   Tests must cover: "A man is walking" -> None, "I think the answer is C" -> C,
   two "answer is" phrases -> the last one, unclosed <think> -> None, a letter outside
   the valid range -> None.
j. Warm-up runs on the first min(warmup, n) samples and is discarded. The main pass
   then runs all n samples.
k. run_id = "<YYYYmmdd-HHMMSS>_<backend>_<4 random hex>". If the dir exists, raise.
   (Spec 0002 adds the git sha and config hash.)
l. load_samples(path): one JSON object per line with Sample's fields. A relative
   media_path is resolved against the jsonl file's directory. Add a small test.
m. Seeding is the backend's job: apply cfg.seed in generate(). FakeBackend ignores it.
