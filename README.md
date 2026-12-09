# ImageNet64 discriminator pretraining

Frozen pretrained **ImageNet64 U-ViT-M/4** generates fake images; an unconditional
CNN is trained from scratch. **Real=1, fake=0**, one raw logit, BCEWithLogitsLoss.
U-ViT remains frozen. Architecture, sampler, image counts and discriminator training
hyperparameters are unchanged. GRPO is not implemented; the fixed real data loader
is reusable by a future online discriminator.

[Notebook](notebooks/discriminator_pretraining.ipynb) · [Validation](docs/VALIDATION_REPORT.md)
· [Audit](docs/CODE_AUDIT.md) · [References](docs/REFERENCE_NOTES.md)

## Conditional discriminator on completed datasets

The new [Kaggle notebook](notebooks/imagenet64_conditional_discriminator.ipynb)
trains a **645633-parameter projection discriminator** from the completed real/fake
uint8 bundles, with seeded blur/noise augmentation. Attach the two saved datasets
and Run All on one T4; no U-ViT, generation, ImageNet preparation or sampler review.
It saves resumable conditional best/last checkpoints, full validation,
blur/noise and class-conditioning diagnostics, and one checksummed final ZIP in
separate directories. Scratch is the default; old-checkpoint warm start/comparison
and an augmentation-disabled ablation are optional.

[Conditional run/config/resume guide](docs/CONDITIONAL_DISCRIMINATOR.md) ·
[Conditional validation report](docs/CONDITIONAL_VALIDATION.md)

The procedure below continues to describe the original unconditional experiment.

## Install and layout

```bash
git clone https://github.com/ViktorLush/discriminator-imgnet.git
cd discriminator-imgnet
python -m pip install -e .
python -m pytest -q
```

Python ≥3.10. requirements.txt is the full dependency list, also read by pyproject.
The independent conditional notebook uses the subset in requirements-conditional.txt.
It includes ml-collections, einops, absl-py and **gdown>=5.2,<6**. Kaggle's compatible
CUDA torch is kept rather than forcibly reinstalled. Observed versions are logged.

```text
src/discriminator_imgnet/
  imagenet_input.py       # read-only ImageNet/CSV discovery and label validation
  inputs.py               # source/cache/weight resolution
  weights.py              # atomic gdown acquisition, checkpoint validation
  data.py                 # immutable manifests and unchanged preprocessing
  real_cache.py           # lossless uint8 cache + independent fixed-bundle API
  assets/imagenet_class_index.json
  ...                     # existing sampler adapter, workers, CNN, training, snapshots
notebooks/discriminator_pretraining.ipynb
configs/                  # configuration mechanism notes; no duplicate defaults
tests/
docs/
```

All executable code is imported from this package. The notebook has no embedded
source, model definition or training-loop copy. Workers use
`python -m discriminator_imgnet.generate_fake`. No datasets, weights, checkpoints,
caches or nested upstream repositories are tracked.

## FULL on Kaggle: exact procedure

1. Download `notebooks/discriminator_pretraining.ipynb` and import it into Kaggle.
2. Accept access to the official [ImageNet Object Localization Challenge](https://www.kaggle.com/competitions/imagenet-object-localization-challenge/data)
   and attach it through **Add Input**. Select **GPU T4 x2** and enable **Internet**.
3. In the first code cell set:

   ```python
   MODE = "FULL"
   GIT_REVISION = "<published full 40-character commit SHA>"
   ```

   Get the actual SHA from GitHub or `git ls-remote <repository-url> refs/heads/main`
   and keep it in your run settings. Research mode requires a concrete SHA.
4. Leave `IMAGENET_ROOT=None`, `VAL_SOLUTION_CSV=None`, `UVIT_CHECKPOINT=None`,
   `UVIT_REPO=None`, `CLASS_INDEX_JSON=None`, `DATASET_VERSION=""`,
   `REAL_DATA_MODE="auto"`, `TRAINING={}`. Paths, labels and official weights are
   resolved automatically. The dataset source/version and hashes are recorded.
5. Run cells through preview and benchmark. Inspect all 64-class DPM50/EM50 pages,
   finite/clipping/RMSE statistics and the two-GPU FP32/FP16 benchmark. Default
   generation remains FP32, batch 8, EM50. It must pass the selected benchmark.
6. In the **Quality review** cell set `SAMPLER_QUALITY_ACCEPTABLE=True` and write
   an actual observation in `QUALITY_REVIEW_NOTE`. Execute that cell and subsequent
   cells: fake generation, discriminator training, evaluation and export.
7. Save/download the exported ZIP files and their `.zip.json` checksums. Working
   storage is not durable across independent Kaggle sessions.

Default MODE remains SMOKE. With default paths it runs synthetic CPU integration
checks only; no ImageNet training is claimed. Restart the kernel before re-running
repository setup or switching revisions, to avoid stale imported modules. Do not
Run All again merely to confirm quality: execute the review cell onward.

## Original ImageNet support

The competition's original layout is read directly:

```text
/kaggle/input/<competition>/
  ILSVRC/Data/CLS-LOC/
    train/n01440764/n01440764_....JPEG
    ... all 1000 WNID directories
    val/ILSVRC2012_val_00000001.JPEG    # flat, unchanged
  LOC_val_solution.csv
  LOC_synset_mapping.txt
```

`ImageId` and `PredictionString` in LOC_val_solution.csv determine validation WNIDs.
The latter contains WNID + four box coordinates, possibly repeated for several
boxes of the same class. Unknown classes, multiple different classes for one image,
duplicate/missing IDs, invalid boxes and image/CSV disagreement are rejected.
**Bounding boxes do not affect crop/preprocessing.** All 1000 train folders and
validation classes are checked against the original U-ViT sorted-WNID convention.
IDs are zero-based 0..999, not one-based competition/devkit numbers.

The small [standard class index](https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json)
is bundled as a readable package asset for offline verification. Its selected class
mapping and original bytes/checksum are included in each new manifest bundle.
Existing grouped `val/WNID/*` sources remain supported. Manual overrides are
`IMAGENET_ROOT` (competition root, ILSVRC root or CLS-LOC itself),
`VAL_SOLUTION_CSV`, `CLASS_INDEX_JSON`, and `INPUT_ROOT`. Discovery prunes image
trees rather than walking every JPEG. Multiple possible roots fail with an explicit
choice request. **No complete ImageNet copy, extraction or reorganization is made.**

## Fixed real subset and portable cache

The canonical subset is unchanged: **100 train/class =100,000**, **10 val/class
=10,000**, all 1000 classes, train seed **42**, val seed **43**. Sorted paths and
Python Random.sample select without replacement. Committed manifests are reused,
never resampled when changing PILOT/FULL. Duplicate paths/content across splits are
rejected. Manifests preserve original filenames, relative paths, class IDs, WNIDs,
source JPEG SHA-256, dataset provenance, label CSV checksum and preprocessing.

Preprocessing is unchanged: **RGB → iterative BOX downsample → BICUBIC short-side
resize → center crop 64×64**. No augmentation. Lossless NPY shards store **uint8 CHW**;
model loading converts to float32 **[-1,1]**. JPEGs are not re-encoded. Cached/direct
outputs are compared exactly; every loaded shard has shape/dtype and checksum checks.
If cache construction is interrupted, source mode resumes from the committed rows
and verifies existing shards. Missing committed manifests cannot be replaced by a
new selection merely because a cache is present.

`canonical_real_uint8_latest.zip` now contains **both** manifests and train/val
uint8 arrays. It is an independent real dataset, sufficient without original JPEGs:

```text
canonical_real/
  manifests/real_train_manifest.jsonl
  manifests/real_val_manifest.jsonl
  manifests/class_mapping.json
  manifests/canonical_class_index.json
  manifests/dataset_metadata.json
  uint8_cache/train/metadata.json, shard_*.npy, shard_*.npy.json
  uint8_cache/val/metadata.json, shard_*.npy, shard_*.npy.json
```

### Cache-only Kaggle / future online discriminator

Attach that saved ZIP as Input. `REAL_DATA_MODE="auto"` finds a unique real bundle
or matching real snapshots under INPUT_ROOT. Set **`REAL_DATA_MODE="cache_only"`**
to explicitly prohibit using source JPEGs or selecting a new subset. A manually
extracted bundle can be supplied via `REAL_BUNDLE_ROOT`; only the selected bundle
is imported into working storage. Ambiguous archives/roots cause an error. For
legacy caches, attach both manifest and real-cache snapshots; new ones need one ZIP.

The reusable loader itself needs **no full ImageNet, network, GPU or U-ViT weights**:

```python
from discriminator_imgnet.artifacts import restore_snapshot
from discriminator_imgnet.real_cache import load_real_bundle, load_fixed_real_train

restore_snapshot("canonical_real_uint8_latest.zip", "/path/to/restored_outputs")
bundle = load_real_bundle("/path/to/restored_outputs/canonical_real")
real_train = bundle.train           # exactly 100,000 images for future online D
real_validation = bundle.validation # exactly 10,000, evaluation only
print(bundle.identity)              # record/pin this in the next experiment

# Require the identical subset in a future job:
real_train = load_fixed_real_train(
    "/path/to/restored_outputs/canonical_real",
    expected_identity=bundle.identity,
)
```

The default canonical loader verifies all 1000 original WNIDs, exact per-class counts,
42/43 seeds, manifests/class-index hashes, split separation, preprocessing and every
cache shard/sidecar. It rejects a reduced SMOKE bundle. `canonical=False` is reserved
for explicit test/SMOKE datasets. Validation is separate; discriminator training also
rejects validation rows or overlapping real splits before optimizer work.
No GRPO or online-discriminator training loop is added.

## Official pretrained U-ViT

Upstream is cloned separately at `ce551708dc9cde9818d2af7d84dfadfeb7bd9034`;
used source bytes are verified against that commit. **Upstream files are unchanged.**
Official [ImageNet64 U-ViT-M/4 weights](https://drive.google.com/file/d/1igVgRY7-A0ZV3XqdNcMGOnIGOxKr9azv/view)
are downloaded via gdown only when no explicit Input, existing local download or
unique checkpoint Input exists. Explicit `UVIT_CHECKPOINT` always takes priority.
Multiple potential weight files require a manual path; unrelated files are not
silently chosen. Correct existing weights are validated and reused without download.

Download uses a .part file; only successful strict state_dict loading, finite-tensor
checks and optional trusted SHA verification allow atomic publication. Incompatible
or changed existing files fail instead of being overwritten. SHA-256, byte count,
source URL, upstream commit and acquisition method are recorded. An observed hash
alone does not authenticate official authorship: set EXPECTED_UVIT_SHA256 if you have
a trusted external checksum. No reference SHA is invented. If Drive fails/quota is
exhausted, download the official file separately, add it as a Kaggle Input and set
UVIT_CHECKPOINT. The error gives these steps. No random-weight fallback exists.

## Unchanged experiment / diagnostics

Defaults live only in `discriminator_imgnet.config`; notebook TRAINING contains
optional overrides. Resolved configuration is persisted. Scientific configuration
and content hashes pin the experiment; physical input/cache paths and source versus
cache-only access are recorded separately so the same data can be relocated on resume.
Different project revision, seeds, scientific settings or dataset/weight hashes still
reject resume. Use the same Git SHA and dependency environment to continue a run.

| Mode | Classes | Real train/val per class | Fake train/val per class | Budget |
|---|---:|---:|---:|---:|
| SMOKE with real inputs | 4 original IDs | 2/1 | 1/1 | 2 steps |
| PILOT | 1000 | 100/10 | 4/2 | 500 steps, configurable 250–500 |
| FULL | 1000 | 100/10 | 16/4 | 2 epochs |

Unchanged CNN: four Conv3×3/stride2 + GroupNorm8 + SiLU blocks, channels
32→64→128→256, global pooling, Linear256→1; **389633 parameters**. AdamW lr=2e-4,
weight decay=1e-4, real batch=64, gradient clip=5, patience=3. Class-matched real/fake
pairs, equal-prior BCE, one raw logit. Validation every 250 steps/epoch or budget end;
best chosen by full validation `0.5*mean(real BCE)+0.5*mean(fake BCE)`.
Fixed train diagnostics: FULL 10k real / 4k fake, persisted membership. Training mode
is restored after validation; metrics include BCE, AUC, accuracy, logits, gap and
fake reuse. AUTO_RESUME=False with old training outputs raises an error.

Generation math is unchanged: original EM50 (or explicitly reviewed EM100), with
per-sample CPU RNG; DPM50 is the quality reference. Initial noises/conditions match
across preview variants. States/coefficients/predictions remain FP32; optional FP16
only autocasts network forward. Both GPUs run independent workers. Stable IDs/seeds
and immutable shards make PILOT fake samples a subset of FULL, with no regeneration.
Generation identity excludes documentation, training and the new data-input modules.

## Checkpoints and persistence

Automatic exports contain:

- `canonical_real_latest.zip`: manifests immediately after creation.
- `canonical_real_uint8_latest.zip`: both real splits + manifests/mapping/metadata.
- `fake_<identity>_latest.zip`: both fake splits, IDs/seeds/provenance, periodic and
  worker exit/error exports.
- `<mode>_run_latest.zip`: best/last checkpoints, optimizer/RNG/cursor/step state,
  transactional index and checkpoint files, metrics/logits/figures, resolved config,
  runtime inputs, seeds, project/upstream/weights/dataset hashes and dependency/GPU info.

Archives and companion SHA files are local outputs in `/kaggle/working/imagenet64_exports`.
Download them or Save Version with outputs. They are not automatic cloud backup.
Restore one latest snapshot per resource into a fresh OUTPUT_ROOT. RESTORE_ARCHIVES
can explicitly restore fake and run snapshots, with AUTO_RESUME=True for continuation.
New real archives are auto-detected; ambiguous matches require explicit paths.

Explicit RESTORE_UPDATES=True advances a previously restored tree only along verified
snapshot lineage with matching previous local hashes. Immutable images/manifests
cannot change; fake registry may grow compatibly. Whole-ZIP checksum (when companion
is present), ZIP CRC and per-payload hashes are checked before data writes. A restore
journal supports retry of the same archive after interruption; do not train/restore
concurrently. CheckpointStore atomically commits index last/best references and repairs
aliases. Keep complete run snapshots, not only a lone .pt. Load trusted checkpoints.

Source copies in snapshots are for audit. Code is imported exclusively from the
verified Git checkout, never from archive-extracted modules. See [upstream MIT
license](docs/UVIT_LICENSE.txt) and [technical reference choices](docs/REFERENCE_NOTES.md).

## Validation and limitations

```bash
python -m discriminator_imgnet.smoke --output /tmp/imagenet-smoke-new
# Optional pinned upstream integration (otherwise those tests explicitly skip):
git clone https://github.com/baofff/U-ViT.git /tmp/uvit-source
git -C /tmp/uvit-source checkout ce551708dc9cde9818d2af7d84dfadfeb7bd9034
UVIT_REPO=/tmp/uvit-source python -m pytest -q
```

[Validation report](docs/VALIDATION_REPORT.md) records actual CPU/fresh-clone checks.
Local tests use synthetic images/checkpoints. No local ImageNet mount, released M/4
weights or two-T4 runtime was available. Google Drive availability, full 110k preparation
on the competition mount, released-weight sample quality, T4 FP32/FP16 throughput/OOM
and actual FULL training/validation must be verified on Kaggle. No ImageNet-trained
CNN checkpoint or fabricated benchmark/quality metric is committed.
