# Conditional discriminator with augmentation

Use [imagenet64_conditional_discriminator.ipynb](../notebooks/imagenet64_conditional_discriminator.ipynb)
for the next experiment after the completed run at
`2e9be37447997789d75678dc017438a25e9fc7d7`. The reference run was inspected in the
user-supplied executed `notebook8dc5e494c1-11.ipynb`; that untracked input is not modified
or published. The existing unconditional pipeline keeps its behavior and output names.

## Run on Kaggle

1. Import the new notebook. Enable Internet for source/dependency setup and choose
   a GPU runtime. One T4 is sufficient; with T4 ×2 only `cuda:0` is used.
2. Add the completed `canonical_real_uint8_latest.zip` and
   `fake_683649ec75584e2331f3_latest.zip` as Inputs, or their unpacked directories.
   Do not add original ImageNet or U-ViT weights.
3. Run All. The default release ref `conditional-augmented-v1` resolves to a full
   commit SHA, recorded before imports and in every training checkpoint. Set
   `GIT_REVISION` to the published full SHA for a strictly pinned repeat/resume.
4. If automatic discovery finds multiple bundles, set `REAL_BUNDLE_ROOT` and
   `FAKE_CACHE_ROOT` explicitly in Configuration. Each accepts the bundle itself,
   an enclosing directory, or its ZIP. A directory is preferred over its packed
   duplicate. Ambiguous directories/archives are rejected.
5. Download `imagenet64_conditional_augmented_exports/conditional_discriminator_final_complete.zip`
   from the final notebook link or save a Kaggle Version with outputs.

Only cache-only dependencies are installed through `requirements-conditional.txt`;
Kaggle's compatible installed CUDA torch remains in place. Dependencies are not
upgraded unconditionally, and observed versions are saved. Python >=3.10.

Default independent paths:

```python
OUTPUT_ROOT = Path('/kaggle/working/imagenet64_conditional_augmented')
EXPORT_DIR = Path('/kaggle/working/imagenet64_conditional_augmented_exports')
RESTORE_ROOT = Path('/kaggle/working/imagenet64_conditional_inputs')
```

ZIP restoration is streamed and checksummed, supports a single wrapper folder and
is retryable. Only manifest-declared dataset data are extracted; archived Python
source is not executed. Mounted inputs are never written. Both ZIP snapshot hashes
and all cache-level checks are verified when present; direct directories use the
same cache/manifest integrity checks. Missing fake checksum sidecars are errors,
not an invitation to repair the read-only input or regenerate images.

Real bundle identity must equal
`33bed852f01d69f6961265b0c1200ef1ca3448efd0bfeeedcb7dba9b9c05101d`;
fake immutable cache identity must start with `683649ec75584e2331f3`.
Every real/fake shard, real manifest row binding, class mapping, split, shape,
dtype, sample ID/seed and per-class count is checked. Real: 100/10 per class;
fake: 16/4 per class, over the same original 1000 zero-based classes.
No sampling, source-image access, resize, center crop, U-ViT construction,
preview, benchmark, or generation occurs in this pipeline.
Normalization is exactly `uint8 -> float32 / 127.5 - 1`.

## Model and experiment

`ConditionalDiscriminator` reuses `Discriminator`'s 32/64/128/256 CNN, GroupNorm(8),
SiLU, global average pool and linear head. A 1000×256 embedding adds a projection:

```python
logit = head(h).squeeze(1) + (h * class_embedding(class_ids)).sum(1)
```

Total parameters: **645633**. Forward returns one raw real/fake logit, without a
sigmoid or classification head. Real=1, fake=0, BCEWithLogitsLoss.
Fake class IDs are generator conditions, not independently verified semantic labels.
There are no auxiliary classification losses or mismatched-label training negatives.

Scratch is the default. For optional initialization/comparison set
`UNCONDITIONAL_CHECKPOINT` to the trusted original `discriminator_best.pt`.
`WARM_START=True` copies the backbone/head, zeros the class embeddings and verifies
bit-for-bit identical logits on held-out images before optimizer updates. Otherwise
the old model is used only for the optional identical robustness comparison.
The original checkpoint SHA is recorded in provenance.

`ConditionalConfig` defaults: seed 42, AdamW lr 2e-4, weight decay 1e-4,
64 real + 64 fake per batch, 5 epochs, gradient clipping 5, FP32,
checkpoints every 100 optimizer steps, validation every 250 steps and epoch end,
patience 3 validation checks. Reused `PairedDataset` matches each real sample with
a fake of the same original class, so each batch has identical class composition
and equal real/fake weights. Every full epoch visits all real training rows;
shuffled fake pools cycle per class and reuse statistics are saved.

Default augmentation, independently per sample/operation on the model device:
Gaussian blur p=.3, sigma .3–.8 pixels, reflect-padded kernel 5; Gaussian noise
p=.2, sigma .01–.03 in [-1,1]. Outputs are clipped to [-1,1]. The probability of
neither is .56. Flip, additive brightness and mean-centered contrast are configurable
and off by default. Domain labels are never inputs to augmentation.
A dedicated seeded device RNG is checkpointed. Source images are not changed.

For the conditional-without-augmentation ablation set
`CONFIG.augmentation.enabled=False` before running and use **separate output/export
paths**. This additional experiment is not automatically launched.

## Validation and interpretation

Evaluation occurs before training, at training validation checks, and after loading
the best checkpoint into a new model. The step-zero checkpoint is eligible for best
selection, allowing an honest outcome when training never improves validation BCE.
Main validation always uses the entire unaugmented 10000 real + 4000 fake split:
`0.5*mean(real BCE) + 0.5*mean(fake BCE)`. Validation images never enter training.
A fixed class-stratified training diagnostic subset (10 real/4 fake per class,
concrete membership saved) provides comparable unaugmented train curves without
re-evaluating the whole training set. Per-step augmented optimization BCE is saved
separately. Best selection uses minimum unaugmented validation BCE.

Saved outputs include BCE, ROC-AUC, balanced/real/fake accuracy, confusion matrices
(rows true fake/real; columns predicted fake/real), per-class metrics, raw logits,
logit quantiles and probability saturation (outside [.001,.999]), gradient norms
before clipping, per-class embedding/last-batch gradient norms, curves and distributions.
Timing includes training/data loading, validation and training wall time; per-step
steps/sec, images/sec, peak allocated/reserved GPU memory and ETA are measured.
ETA estimates the full remaining budget without early stopping; it excludes final
robustness/export work. Heartbeats/tqdm cover long reads, checks and evaluations.

Paired robustness uses all validation images and blur sigmas
`[0, .25, .5, .75, 1, 1.5]`; noise uses `[0, .01, .02, .03, .05, .1]`.
For each: clean/clean, clean/fake transformed, real transformed/clean,
both transformed. The same 5×5 reflect Gaussian is used for both discriminator
models; larger sigmas are truncated by this finite kernel. Noise draws are seeded
and shared across intensities; clipping is recorded in the protocol.
Raw aligned scores/deltas and CSV/JSON preserve mean scores, signed/absolute changes,
AUC, BCE, accuracy and fake-as-real fractions. Transform each domain once and combine
its aligned scores, avoiding three redundant model passes. Optional unconditional
comparison writes separate results, a combined CSV and a direct comparison plot.

Conditioning diagnostics use a seeded random permutation of class identities
without fixed points. Original-class histograms remain balanced, and all supplied
conditions are wrong. Save raw correct/wrong scores, signed/absolute/RMS changes,
BCE/AUC changes and embedding norms. An incorrect condition need not decrease a
logit: the task is conditional density-ratio estimation, not semantic matching.
Per-class results based on 10 real/4 fake have high statistical uncertainty.

Under equal domain priors and matched class priors the ideal logit estimates
`log Q_data(x|y) - log P_generator(x|y)`. Augmentation generally changes both
conditional distributions. Finite-model accuracy alone does not establish a good
reward or frequency robustness. Comparing the old unconditional model against this
experiment measures the joint effect of conditioning and augmentation. Reward
hacking is not declared solved; testing it requires subsequent GRPO work.
No GRPO or online discriminator training is implemented here.

## Persistence and resume

`checkpoints/conditional_discriminator_best.pt` and
`checkpoints/conditional_discriminator_last.pt` contain model/optimizer states,
architecture, 1000-class count, hyperparameters, augmentation, FP32 metadata,
epoch/next-batch/global-step cursor, Python/NumPy/torch/device-augmentation RNG states,
best/current/latest validation with their exact steps, patience/history,
dataset identities, Git commit, initialization and full provenance.

The existing transactional `CheckpointStore` now accepts an optional alias prefix;
its default unconditional names/behavior are unchanged. Atomic index publication
commits last/best together. Recovery repairs interrupted aliases. After each save,
a fresh conditional model verifies every deserialized parameter/buffer. Verification
does not consume training RNG. Resume rejects config/provenance/dataset drift and
restores exact partial-epoch ordering and augmentation RNG. It preserves early stopping.

In the same session keep `AUTO_RESUME=True` and restart the kernel, then Run All.
For a new session attach the final complete export, set `RESUME_ARCHIVE`, use an
empty OUTPUT_ROOT and the same recorded Git SHA, dependency/device setup and config.
Attach the original two datasets again. If warm-started, attach the same original
checkpoint as well to verify its provenance. Restore includes atomic transaction
files/index and both best/last checkpoints: a lone last file cannot recover a
previously selected best. Do not mix experiments or restore concurrently with training.
For a run interrupted before final export, preserve and reattach the complete
OUTPUT_ROOT (especially checkpoints/index/transactions and diagnostic manifest).

Final ZIP is published atomically and contains only an allowlist of run outputs
and source/docs/tests, plus `SHA256SUMS.json`. Every entry checksum and ZIP CRC is
checked after writing; an adjacent `.zip.json` records its overall SHA256.
It includes checkpoint transactions needed for recovery and excludes all dataset
images, ImageNet originals, U-ViT weights and other experiment outputs.
`restore_final()` verifies the archive before writing outputs to an empty run.

## Local verification

```bash
python -m pip install -e .
python -m pytest -q
python -m discriminator_imgnet.conditional_smoke --output /tmp/conditional-smoke
```

Smoke builds explicitly synthetic small cached datasets through existing writers,
deletes the source images, restores both ZIPs, trains/resumes on CPU, evaluates,
runs robustness and conditioning diagnostics, plots and verifies the final ZIP.
It does not produce an ImageNet-trained checkpoint. See
[CONDITIONAL_VALIDATION.md](CONDITIONAL_VALIDATION.md) for executed tests and limits.
