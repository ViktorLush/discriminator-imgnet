# Validation report — 2026-12-07

## Executed locally before publication

- Python 3.11.15, macOS ARM64, torch 2.15.0 CPU; no CUDA device.
- Installed the refactored src package editable into the test environment.
- `python -m pytest -q tests`: **34 passed, 1 skipped**, 21.12 s; repeated after final code edits: 19.97 s.
- The sole skip is real CUDA/model-forward FP16 stability. Official U-ViT source
  tests ran against pinned `ce551708dc9cde9818d2af7d84dfadfeb7bd9034`.
- ml-collections 1.1.0 is installed, is explicitly declared in requirements.txt,
  and has a direct non-skipping package regression test. Tests do not hide missing
  dependencies behind optional imports.
- Notebook v4 schema and every code cell compile as Python. Repository URL and
  research-mode 40-character revision guard are tested. No encoded Python sources,
  sys.path injection, CNN or training loop are present in notebook cells.

- Synthetic CLI SMOKE completed: exact cached/direct real tensors, stable original
  IDs 2/9, two optimizer steps with interruption/resume, best-checkpoint round-trip;
  report explicitly marks synthetic_only=True and research_metrics_produced=False.
- Staged audit: 32 text files, no file ≥1 MB, no binary dataset/weights/cache/archive,
  nested tracked Git tree or common credential signature. CNN source is byte-for-byte
  identical to the pre-refactor implementation. git diff --cached --check passed.

## Coverage retained and added

Original regression coverage: canonical IDs/paths/seeds/hash reuse, split duplicate
rejection, corruption checks, immutable incremental PILOT→FULL shards, per-sample
noise streams, class-matched batches, original U-ViT preprocessing/EM/DPM API,
unchanged CNN/raw logits/equal-prior BCE, exact optimizer and model resume, diagnostic
plots, worker failure cleanup, transaction interruption at four publication stages,
PILOT budgets and stale-metric detection, real cache equivalence, 64 paired preview
conditions and optional EM100.

New checks: installed imports from unrelated cwd and declared ml_collections,
`python -m` worker help and actual spawn argv, source-free repository notebook and
revision guard, centralized modes/canonical seed, fixed stratified diagnostic
membership, full validation counts, return to training mode between steps, rejection
of new runs over old outputs, checkpoint loading after directory relocation,
sequential growing-cache and advancing-checkpoint snapshots, rollback/incompatible
identity rejection, exclusion of docs/training code from generation cache identity.

## Publication / fresh-clone verification

Publication and fresh-clone installation/testing are recorded after those actions
actually complete. A local passing suite alone is not evidence of publication.

## Not executed here

No Kaggle T4 hardware, ImageNet dataset or released U-ViT-M/4 checkpoint is available
in this local environment. Therefore the following remain to be executed on Kaggle:

- Strict loading and visual quality of the released checkpoint on actual images.
- DPM50/EM50 and, if needed, EM100 quality comparison with matched initial noise.
- FP32/FP16 finite/stability and quality checks on two T4.
- Actual memory/throughput benchmark and batch-size selection.
- PILOT/FULL ImageNet discriminator training and real validation metrics.

No ImageNet-trained discriminator checkpoint, generated pretrained samples, GPU
throughput numbers or research metrics are fabricated or committed. Synthetic test
weights/images serve only integration checks.
