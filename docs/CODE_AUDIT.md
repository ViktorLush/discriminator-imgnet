# Code audit — 2026-12-07

The existing mathematical implementation and experimental scope were retained.
The prior delivery duplicated Python modules in an encoded notebook payload. That
packaging prevented normal imports, obscured code review and allowed module copies
to diverge. The payload, old notebook and its builder were removed. All executable
project logic now lives in the installable src/discriminator_imgnet package; the
notebook only configures and orchestrates imports from a verified Git checkout.

## Preserved components

Canonical 100/10 ImageNet manifests, original class IDs and checksums; exact original
center crop; uint8 real cache; stable incremental fake IDs/seeds/shards; official
frozen M/4 loading; original EM and DPM math; independent CUDA workers and paired-noise
64-class comparison; FP32/model-forward FP16 benchmark; matched class batches; unchanged
389633-parameter CNN; equal-prior BCE; step budget/validation; transactional last/best
index recovery and exact mid-epoch optimizer/RNG resume.

## Review findings resolved

| Finding | Resolution / regression evidence |
|---|---|
| Flat modules and script workers depended on paths | src package, relative imports, module subprocess entry, editable install and unrelated-cwd import test |
| Interim diagnostics evaluated all training images | Fixed class-stratified real/fake membership persisted with seed and fingerprints; FULL 10k/4k; complete validation retained |
| evaluate left model in eval mode | Explicit model.train before subsequent optimizer steps; forward-hook regression checks both steps |
| New run could overwrite old metrics/checkpoints | Clear early error when resume=None with existing training artifacts |
| Newer snapshots conflicted with older restored metadata | Explicit lineage-verified update, compatible cache registry growth, immutable data checks, checkpoint index published last, retry journal |
| Missing ml_collections in independent review | Declared runtime dependency in requirements used by package installation; explicit import in tests |
| Provenance did not identify project Git revision | Origin/clean revision/import path checks; workers recheck current project; checkpoints contain project/upstream/manifests/config/dependencies/GPU/seeds |
| Whole-project changes could invalidate reusable cache | Cache identity hashes generation implementation only, excluding docs and training modules |

Checkpoint files contain state_dict tensors and primitive metadata/RNG states, not
serialized project model instances. Loading works after package/directory relocation.
Trusted checkpoint pickle is required for optimizer/NumPy RNG state.

## Limits retained explicitly

CPU tests do not establish pretrained image quality, performance or FP16 stability
on T4. Kaggle benchmark and visual review must run with the actual checkpoint.
Deterministic CPU noise streams do not guarantee bitwise-identical GPU outputs across
kernels/batch sizes/software versions; those settings are recorded. Snapshot export
is not durable remote storage. Restore must be completed/retried before training;
it does not claim whole-archive filesystem atomicity.

External reference choices and upstream MIT attribution are in REFERENCE_NOTES.md
and UVIT_LICENSE.txt. U-ViT is a separately cloned pinned repository, not a submodule
or nested tracked repository. No weights, datasets, generated caches or old MNIST
notebooks are published. No GRPO was added.
