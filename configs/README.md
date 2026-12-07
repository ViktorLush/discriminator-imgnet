Defaults live only in `discriminator_imgnet.config`: MODE_PROFILES, training_defaults,
and ExperimentConfig. The notebook exposes inputs and a TRAINING overrides dictionary.
`ExperimentConfig.resolve()` merges overrides once and writes all effective values to
`runs/<mode>/config.json`. Unknown training keys fail. No independent YAML defaults.

SMOKE uses synthetic data without inputs, or four original class IDs with inputs.
PILOT and FULL always share the canonical seed-42 100/10 real manifests.
FULL diagnostics: 10 real and 4 fake per class; PILOT: 4/2; SMOKE: 2/1.
