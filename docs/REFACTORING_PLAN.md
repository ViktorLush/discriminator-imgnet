# Refactoring plan and implemented result

1. Audit existing modules, tests, official-source integration and notebook orchestration.
2. Preserve sampler math, preprocessing, canonical data contracts and unchanged CNN.
3. Move modules into src/discriminator_imgnet; add pyproject and module worker entry.
4. Replace notebook source bundling with visible clone/revision/install/import cells.
5. Centralize mode profiles and resolved configuration; extend Git experiment provenance.
6. Persist efficient diagnostic train membership, restore train mode, isolate new runs.
7. Support explicit sequential snapshot advances and reject incompatible mutations.
8. Run local package/tests/synthetic SMOKE and inspect staged sources/secrets/binaries.
9. Commit and push without force to the requested GitHub repository after checking refs.
10. Fresh-clone the published revision, install its declared dependencies and package,
    repeat imports/tests/notebook syntax/SMOKE/checkpoint checks, record actual outcomes.

The resulting notebook is notebooks/discriminator_pretraining.ipynb. It contains no
model/training source copies. Readable modules are the sole implementation. No
framework migration, architecture change, GRPO, or sampler rewrite was included.


## Kaggle/full-data follow-up

Implemented read-only original ImageNet + flat CSV labels, bounded input discovery,
automatic validated official checkpoint acquisition, independent real-bundle loading,
content-bound source/cache relocation on resume, complete selected-image exports,
leakage guards, notebook defaults and regression coverage. Architecture, sampler,
counts and training defaults are preserved. Publish a clean tested commit; verify
it from a fresh clone. Real hardware/data limitations remain explicit in validation.
