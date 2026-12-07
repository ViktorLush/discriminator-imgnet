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

## Publication / fresh-clone verification — executed

Initial code was committed and pushed to `main` as
`d10d86be46fff41fa905df615e988400e75096e3` in
[the requested GitHub repository](https://github.com/ViktorLush/discriminator-imgnet).
GitHub confirmed the new branch; the published pyproject.toml was independently
read through GitHub API. HTTPS CLI credentials were unavailable; the existing
SSH identity authenticated as ViktorLush and performed the actual git push.
No force push was used.

After that push:

1. Cloned the public GitHub repository into a fresh directory, without copying
   source/output files from the original workspace. Verified HEAD and clean status.
2. Created a separate Python 3.11.15 venv without system site-packages and executed
   **`python -m pip install -e .`**, including normal isolated build and all declared
   dependencies. Installation succeeded; **pip check: No broken requirements found**.
3. Verified package imports from outside the repository and `python -m
   discriminator_imgnet.generate_fake --help`. Module __file__ points into the
   new GitHub checkout, not the original workspace.
4. Separately cloned official U-ViT and checked out the pinned upstream commit.
   No pre-existing local U-ViT directory was used for this check.
5. Ran the full suite in that clone/venv with UVIT_REPO pointing to the separate
   pinned clone: **34 passed, 1 skipped in 61.06 s**. Only CUDA was skipped.
6. Validated notebook v4 schema and executed **all 11 code cells** of the published
   notebook in order. Only Kaggle working paths and selected published SHA were
   adapted in memory; notebook sources were not edited or copied into modules.
   Its own Git fetch/checkout, dependency/package installation, import verification,
   project provenance, synthetic pipeline and final ZIP export all succeeded.
7. Synthetic notebook SMOKE performed two optimizer steps with interruption/resume,
   exact real-cache comparison and best-checkpoint model/optimizer round-trip.
   Its report records synthetic_only=True and research_metrics_produced=False.
   Git provenance recorded the selected SHA and clean=True.

Fresh environment versions: torch **2.15.0**, numpy **2.4.6**, ml-collections **1.1.0**,
Pillow **13.0.0**, scikit-learn **1.9.1**, nbformat **5.11.1**, pytest **9.2.0**.
These are observed versions, not a claim about the Kaggle preinstalled environment.

A further local targeted regression injected interruption during an advancing
snapshot restore, then retried the same journalled archive successfully. It also
verified cache growth, consistent new optimizer/validation step, rejection of
rollback and rejection of changed sampler identity. That additional assertion is
included in the existing snapshot regression test; test count remains 34.
Documentation/test updates after the initial published check do not change the
runtime package or notebook, and do not invalidate fake generation identity.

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
