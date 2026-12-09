# Conditional discriminator validation — 2026-12-09

## Executed locally

Environment: Python 3.11.15, macOS ARM64, torch 2.15.0, CPU (no CUDA).
The implementation was based on repository commit
`2e9be37447997789d75678dc017438a25e9fc7d7` and the supplied executed
`notebook8dc5e494c1-11.ipynb`, including its cache identities, final metrics,
class-matched pairing and successful training settings. Its recorded real metrics
are historical evidence, not results from this conditional experiment.

- Full regression suite: **72 passed, 1 skipped in 32.51 seconds**.
  The skip is the existing real CUDA FP16 stability test; no CUDA test is reported
  as passed. All 58 existing CPU tests and 14 new conditional test cases passed.
- Conditional suite: **14 passed in 16.14 seconds**, including the optional old
  unconditional comparison. Timings are local test execution, not T4 throughput.
- Dependency consistency: `uv pip check` checked 70 packages with no incompatibilities.
  Missing local `gdown` initially caused six existing tests to fail; installing the
  already-declared dependency resolved those failures. It is not required by the
  new cache-only notebook. IPython was installed only to exercise notebook cells.
- Model forward/backward: exact **645633** parameter count, one logit/image,
  gradients in the CNN and used class embeddings (including IDs 0 and 999).
  Unused embeddings have zero data gradient. Wrong tensor dtype is rejected.
- Warm start: saved synthetic unconditional weights, zeroed new embeddings and
  verified bit-for-bit equal logits on identical images before updates.
- Augmentation: seeded outputs reproduce exactly, different seeds change outputs,
  FP32/range/identity/constant-image and blur gradient checks pass. The configured
  noise rate and domain-independent application were checked on repeated inputs;
  flip/brightness/contrast paths and invalid probabilities were exercised.
- Real/fake loading: synthetic caches created through the existing writers,
  original source images deleted before loading. Normalized real tensors exactly
  match stored uint8 arrays. Non-contiguous original IDs 2/9 remain unchanged.
  Class matching and coverage of the available fake pool are checked.
- Both completed datasets loaded from ZIP and directory, including wrapper-folder
  archives, direct roots, ambiguity rejection and retryable restore. Wrong identity,
  corrupt real/fake shards, missing fake sidecar, modified ZIP payload and path
  traversal are rejected. The read-only loader does not recreate a missing sidecar.
- Resume: uninterrupted weights match resumed weights **bit-for-bit** after an
  interruption at step 1 (not validated), step 2 (validation), and step 4 (epoch
  boundary), over two synthetic epochs with augmentation. Configuration and
  provenance drift are rejected. Unvalidated checkpoints have no current-step
  validation attached; latest validation carries its actual step.
- Early stopping/patience and step-zero best selection survive resume. A damaged
  public checkpoint alias is recovered from the committed atomic transaction.
  Every published checkpoint is loaded into a newly created conditional model.
- Evaluation uses every synthetic validation image, confusion-matrix counts match,
  and all four blur/noise scenarios preserve clean scores where expected. Sigma
  zero is exactly the identity. Wrong conditions are a derangement of class IDs;
  embedding changes and correct/wrong BCE/AUC are measured, without a sign assumption.
- Old unconditional evaluation runs the identical synthetic images and transformations,
  produces combined comparison CSV and plot, and preserves the original checkpoint.
- Final archive: best/last and atomic store, source, conditional requirements,
  runnable notebook, diagnostics and figures are present. All member SHA256 and ZIP
  CRC checks pass; no dataset paths are included. Restore to a new run supports
  checkpoint loading and complete-run resume without extra optimizer steps.
- Standalone synthetic smoke command completed: both datasets restored from ZIP,
  source images absent, four optimizer steps across interruption/resume, final
  evaluation, frequency/conditioning diagnostics, plots and verified final archive.
  The smoke archive is explicitly synthetic; it is not an ImageNet-trained model.
- Notebook schema validated and every code cell compiled. Additionally all **11
  workflow code cells (sections 2–12)** executed on tiny synthetic completed caches,
  including every default blur/noise sigma and final ZIP export. The source-install
  cell was not executed in this local notebook run. Runtime paths/training size,
  canonical count/identity checks and clean-Git preconditions were adapted for the
  synthetic local environment. This is not a real Kaggle Run All claim.
- Synthetic training/robustness figures were opened and visually inspected.
- `git diff --check` and Python module compilation passed.

## Limits and required Kaggle validation

The actual two input archives, trained old unconditional checkpoint and a T4
runtime are not present in the workspace. Consequently full 100000/16000 training
and 10000/4000 validation ingestion, real conditional training metrics, real model
quality, T4 deterministic-kernel compatibility, throughput/memory and the live
Kaggle download UI remain to be verified when running the delivered notebook.
Only synthetic cache loading/weights/metrics were produced locally.

The notebook enforces the real/fake identities and every canonical class count;
synthetic-only relaxations are confined to tests and smoke helpers. No real dataset
errors are silently replaced with synthetic inputs. Local test weights are not
shipped as a trained discriminator. The final trained checkpoint and experiment
ZIP are produced by the actual Kaggle run, not fabricated here.

The optional baseline comparison combines the effects of conditioning and
augmentation; use a separate augmentation-disabled conditional run to isolate the
augmentation effect. Per-class metrics have only 10 real and 4 fake validation
samples. Blur uses a fixed 5×5 kernel, so larger sigma is truncated. Augmentation
changes the density-ratio target; robustness must be measured and reward hacking
requires a later GRPO experiment.

## Files changed

- `notebooks/imagenet64_conditional_discriminator.ipynb`: independent 12-stage Kaggle workflow.
- `requirements-conditional.txt`: cache-only dependency subset.
- `src/discriminator_imgnet/conditional.py`: projection model and optional verified warm start.
- `src/discriminator_imgnet/conditional_config.py`: experiment/augmentation defaults and pinned dataset identities.
- `src/discriminator_imgnet/augmentation.py`: seeded batched blur/noise and optional color/flip transforms.
- `src/discriminator_imgnet/conditional_data.py`: ZIP/directory discovery and read-only exhaustive cache checks.
- `src/discriminator_imgnet/conditional_training.py`: FP32 matched training, metrics and exact resume.
- `src/discriminator_imgnet/conditional_evaluation.py`: full validation, frequency tests, conditioning and plots.
- `src/discriminator_imgnet/conditional_pipeline.py`: provenance, notebook orchestration and verified exports/restores.
- `src/discriminator_imgnet/conditional_smoke.py`: explicitly synthetic CPU integration.
- `src/discriminator_imgnet/checkpoint_store.py`: optional alias prefix; unconditional default unchanged.
- `tests/test_conditional.py`: 14 conditional tests/cases.
- `README.md`: entry point for the independent workflow.
- `docs/CONDITIONAL_DISCRIMINATOR.md`: configuration, data protocol, interpretation and resume guide.
- `docs/CONDITIONAL_VALIDATION.md`: this report.

Original `discriminator.py`, `training.py`, `real_cache.py`, `fake_cache.py`,
preprocessing, generation/sampler/U-ViT modules and previous notebooks were not
modified. The user's untracked executed reference notebook remains untracked.
