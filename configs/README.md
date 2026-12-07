Defaults live only in `discriminator_imgnet.config`: MODE_PROFILES, training_defaults,
and ExperimentConfig. The notebook exposes inputs and a TRAINING overrides dictionary.
`ExperimentConfig.resolve()` merges overrides once and writes all effective values to
`runs/<mode>/config.json`. Unknown training keys fail. No independent YAML defaults.

SMOKE uses synthetic data without inputs, or four original class IDs with inputs.
PILOT and FULL always share the canonical seed-42 100/10 real manifests.
FULL diagnostics: 10 real and 4 fake per class; PILOT: 4/2; SMOKE: 2/1.

Kaggle input defaults: IMAGENET_ROOT/VAL_SOLUTION_CSV/UVIT_CHECKPOINT=None enables
auto-resolution in FULL/PILOT. REAL_DATA_MODE is auto, source or cache_only;
REAL_BUNDLE_ROOT is an optional extracted selected-image bundle. Source directories,
flat validation CSV, checkpoint Inputs and saved real snapshots are discovered below
INPUT_ROOT without walking the full JPEG tree. Training defaults/image counts did
not change. runtime_inputs.json records physical paths; checksums/identity and all
scientific settings remain pinned for reproducible resume after relocation.
