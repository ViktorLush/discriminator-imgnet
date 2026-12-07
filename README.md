# ImageNet64 discriminator pretraining

Frozen pretrained **U-ViT-M/4** generates our fake images; an unconditional CNN is
trained from scratch to separate them from ImageNet64. Real label **1**, fake **0**;
one raw logit per image, `BCEWithLogitsLoss`. No GRPO, discriminator guidance,
time-dependent discriminator, pretrained feature extractor or U-ViT fine-tuning.

[Open Kaggle notebook](notebooks/discriminator_pretraining.ipynb) ·
[Code audit](docs/CODE_AUDIT.md) · [Validation](docs/VALIDATION_REPORT.md) ·
[References](docs/REFERENCE_NOTES.md)

## Layout and installation

```text
src/discriminator_imgnet/    # data, caches, official U-ViT adapter, workers, CNN, training
configs/                    # explains the one configuration mechanism
notebooks/discriminator_pretraining.ipynb
tests/                     # synthetic CPU and optional official/CUDA checks
docs/                      # audit, validation, references, upstream MIT license
pyproject.toml
requirements.txt            # sole dependency list, also read by pyproject.toml
```

Python ≥3.10, tested on Python 3.11. Install into your chosen environment:

```bash
git clone https://github.com/ViktorLush/discriminator-imgnet.git
cd discriminator-imgnet
python -m pip install -e .
python -m pytest -q
```

Runtime dependencies explicitly include **ml-collections**, einops and absl-py for
original U-ViT imports. Kaggle supplies CUDA-enabled torch; installation does not
force reinstall an already compatible build. Actual versions are logged. Package
imports work from any current directory; no `sys.path` edits are used.

```python
from discriminator_imgnet.discriminator import Discriminator
from discriminator_imgnet.data import prepare_canonical_manifests
from discriminator_imgnet.training import train_discriminator
```

## Kaggle execution

1. Upload `notebooks/discriminator_pretraining.ipynb` to Kaggle. Enable Internet;
   select **2 × T4** for PILOT/FULL. The notebook clones this repository and installs
   its package; all code is visible in `src/`, with no source payload in the notebook.
2. Start with **SMOKE**, default inputs `None`. Run All executes synthetic CPU
   manifests/cache/training/resume/checkpoint checks, without weights or ImageNet.
3. For real data, add ImageNet and the official M/4 checkpoint as Kaggle Inputs.
   Set `IMAGENET_ROOT`, `UVIT_CHECKPOINT`, `DATASET_VERSION`, and optionally
   `CLASS_INDEX_JSON`, `UVIT_REPO`, `EXPECTED_UVIT_SHA256`. Paths must match the
   actual Inputs. No dataset or weights are downloaded implicitly.
4. Set MODE to PILOT and `GIT_REVISION` to a **published full 40-character SHA**.
   Obtain it from GitHub or `git ls-remote <repository-url> refs/heads/main` and
   keep it in your run settings. Research mode refuses a branch name or missing SHA.
   SMOKE alone may resolve current main. Setup verifies origin, clean status,
   fetched revision and imported module paths, and logs actual HEAD. Restart the
   kernel before switching revisions or repeating repository setup.
5. Run preparation, real visualization, pretrained checkpoint load, sampler
   comparison and GPU benchmark. Preview covers 64 fixed diverse classes with the
   same conditions and initial noises for DPM50/EM50. Inspect every comparison page;
   set `PREVIEW_EM100=True` and compare EM100 if EM50 looks inadequate. Changing
   selected steps to 100 requires another preview/benchmark and creates a new cache.
6. Select a finite, visually acceptable precision/batch combination that passes the
   **two-GPU** benchmark. Default FP32; FP16 autocasts **only model forward** while
   weights, SDE states, coefficients and predictions remain FP32. Numerical checks
   and RMSE/clipping statistics supplement visual review. Set
   `SAMPLER_QUALITY_ACCEPTABLE=True` and a substantive `QUALITY_REVIEW_NOTE` in the
   review cell. Then generate missing fake shards and train the CNN.
7. Download snapshots / Save Version with outputs before the session ends. Connect
   the latest snapshots as Inputs in the next session. Working storage is ephemeral.

The notebook is orchestration: it imports configuration and stage functions from
the installed package. It does not contain CNN or training-loop copies.

## ImageNet and pretrained source

Expected original, extracted ImageNet layout:

```text
IMAGENET_ROOT/train/n01440764/n01440764_....JPEG
IMAGENET_ROOT/val/n01440764/ILSVRC2012_val_....JPEG
... all 1000 canonical WNID directories in both splits
```

Validation must be reorganized using official ground truth. Flat validation and
incorrect class mappings are rejected. The standard zero-based class index must
agree with sorted WNIDs (the original U-ViT conditioning convention). No renumbering
of a selected subset. Record the actual dataset release/repack in DATASET_VERSION.

U-ViT source is cloned **separately**, pinned to
`ce551708dc9cde9818d2af7d84dfadfeb7bd9034` from
[baofff/U-ViT](https://github.com/baofff/U-ViT). Used source files are checked against
committed bytes. Attach the official **ImageNet64 U-ViT-M/4** raw state_dict linked
in [upstream README](https://github.com/baofff/U-ViT#pretrained-models); loading is
strict, all parameters frozen. No random-weight fallback. The actual checkpoint
SHA-256 is always saved. Upstream code is imported in an isolated package namespace
without modifying `sys.path` or vendoring its repository. See
[reference details](docs/REFERENCE_NOTES.md) and [upstream license](docs/UVIT_LICENSE.txt).

Real preprocessing matches the original deterministic center crop: RGB, iterative
BOX downsample, BICUBIC short-side resize, 64×64 center crop, uint8 CHW,
float32 `/127.5-1`. No augmentation. Optional real cache stores the same uint8
arrays with per-shard checksums and direct/cached exact comparison. Fake outputs
are clamped and rounded onto the same uint8 representation.

## Configuration and immutable data

All defaults live in `discriminator_imgnet.config`: ExperimentConfig and
MODE_PROFILES. Notebook TRAINING is an overrides dictionary, validated and merged
once. Resolved values are saved in `runs/<mode>/config.json`; unknown keys fail.

| Mode | Classes | Real train / validation per class | Fake train / validation per class | Step budget |
|---|---:|---:|---:|---:|
| SMOKE with real inputs | 4 original IDs | 2 / 1 | 1 / 1 | 2 |
| PILOT | 1000 | 100 / 10 | 4 / 2 | 500 default; configurable 250–500 |
| FULL | 1000 | 100 / 10 | 16 / 4 | 2 epochs default |

PILOT/FULL share `canonical_real/manifests` and `canonical_real/uint8_cache`.
Canonical real selection always uses train seed 42, validation seed 43, independently
of the experiment SEED used for fake generation/training. Manifests contain relative
paths, original IDs, WNIDs and SHA-256; metadata contains seeds and selection algorithm.
Reuse verifies source and manifest hashes. No new real subset is selected by mode.

Fake cache identity includes official weights/source, sampler, steps, precision,
relevant generation files, class IDs, seed namespace, shard size and representation.
It excludes requested counts, MODE, documentation and unrelated training code.
Samples have stable IDs/seeds; PILOT 4+2 is a subset of FULL 16+4. Each shard covers
one sample index in a fixed class group, so expansion adds files and never rewrites
old images. The registry grows; requesting PILOT after FULL is a view. Changing
relevant generation code starts a new namespace; pre-package caches require explicit
migration rather than silent reuse with new provenance.

## Training, diagnostics and checkpoints

CNN is unchanged: four stride-2 Conv3×3/GroupNorm8/SiLU blocks with channels
32→64→128→256, global pooling, Linear256→1, **389633 parameters**. AdamW; equal numbers
of class-matched real/fake images in every batch. Class IDs are never CNN inputs.
Full epochs cover every real image; fake pools cycle deterministically per class.

Default validation interval is 250 optimizer steps, also at epoch/budget end.
**Full held-out validation** selects best by equal-prior BCE:
`0.5*mean(real BCE) + 0.5*mean(fake BCE)`, regardless of different sample counts.
Interim train diagnostics use a persisted fixed class-stratified subset:
FULL 10 real + 4 fake/class (10k/4k), PILOT 4+2/class, smaller in SMOKE. Concrete
membership and selection seeds are in `metrics/train_diagnostic_manifest.json`.
Training data is unchanged. History/plots label diagnostic train and full validation
explicitly. BCE, AUC, balanced/source accuracy, logit statistics, generalization gap,
gradient norms and actual fake reuse counts are saved. Model train mode is restored
after each validation. Before/after logits and per-class validation are retained.

`checkpoints/discriminator_last.pt` and `discriminator_best.pt` contain model state,
optimizer, epoch/cursor/step, RNG states, hyperparameters, architecture, preprocessing,
provenance and step-associated validation metrics. A checkpoint at an unvalidated
step has current metrics=None; latest_validation carries its own step. One atomic
`checkpoint_index.json` commits last/best immutable transactions together; aliases
are recoverable after either alias write fails. Best selection always uses weights
whose own full validation metrics were saved.

AUTO_RESUME=True recovers index and resumes last with strict configuration/provenance
checks. Keep the **same Git SHA**, manifests, fake view and environment. The full run
snapshot includes index/transactions, metrics and config; a lone alias is insufficient
for complete experiment recovery. AUTO_RESUME=False in an existing training run
raises an error. Choose a new OUTPUT_ROOT for a new run instead of mixing results.
Low-level `load_checkpoint` also supports copying a complete checkpoint directory to
a new location; state_dict files have no old Python-module pickle dependencies.
Only load trusted checkpoints because optimizer/RNG loading uses PyTorch pickle.

## Persistence and snapshot restore

Manifests are exported immediately. Real cache exports are separate. Fake shards are
exported periodically and on worker exit/error. Each committed checkpoint exports the
run, and final export adds plots. These ZIP files are **local export artifacts**;
download them or use Kaggle Save Version outputs. They are not automatic cloud backup.

For each resource use its **latest** named snapshot and companion checksum:

- `canonical_real_latest.zip` (or smoke equivalent): canonical manifests/class index.
- `canonical_real_uint8_latest.zip`: optional real cache.
- `fake_<identity>_latest.zip`: expanding fake cache registry/shards.
- `<mode>_run_latest.zip`: run config, provenance, checkpoints, metrics, figures and manifests.

Restore one latest archive per resource into a fresh OUTPUT_ROOT through notebook
RESTORE_ARCHIVES. Do not mix obsolete run snapshots with newer copies of the same run.
Latest archives can be restored directly without their predecessors. To advance an
already restored tree explicitly set RESTORE_UPDATES=True (`restore_snapshot(...,
update=True)`). Snapshot lineage/ancestor IDs and previous hashes must match;
modified local files and unrelated lineages cause errors. Fake metadata may only
grow with the same cache identity, and immutable shards/manifests cannot change.
Checkpoint/metric updates are allowed within that verified lineage; stale checkpoint
transactions are removed after the new index is published. Do not run restore and
workers concurrently. Restore preflights every payload; if interrupted, retry the
same archive using its journal before running other work. Filesystem-wide atomicity
across an archive is not assumed. After restore, CheckpointStore repairs aliases.

Source snapshots are readable copies for audit; **the notebook imports only the Git
checkout**, never modules extracted from archives. The run provenance records project
URL, Git SHA, clean status, dependency/GPU info, all resolved settings and seeds,
manifest hashes and upstream weights/source hashes. Workers recheck live revision.
A changed project revision cannot silently resume an older experiment.

## Local validation

```bash
# Synthetic end-to-end CLI, no ImageNet / released weights / GPU needed:
python -m discriminator_imgnet.smoke --output /tmp/imgnet-smoke-new
# Optional original-sampler/preprocessing integration tests:
git clone https://github.com/baofff/U-ViT.git /tmp/uvit-source
git -C /tmp/uvit-source checkout ce551708dc9cde9818d2af7d84dfadfeb7bd9034
UVIT_REPO=/tmp/uvit-source python -m pytest -q
# Worker entry is independent of cwd:
python -m discriminator_imgnet.generate_fake --help
```

Without UVIT_REPO the official source tests are explicitly skipped. Missing
ml_collections is a dependency error, not a skip. CUDA stability requires real GPU.
[Validation report](docs/VALIDATION_REPORT.md) distinguishes executed CPU checks from
unexecuted T4 benchmark, ImageNet training and released-checkpoint quality evaluation.
No discriminator trained weights or real throughput numbers are included in GitHub.
