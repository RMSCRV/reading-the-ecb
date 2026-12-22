# Validation

`python validation/validate.py` runs two checks and writes [`RESULTS.md`](RESULTS.md). It needs the full history in `data/ecb.sqlite`.

1. **Published labels.** Does the model agree with ECB sentences labeled by Shah et al. (2025)? The labels are downloaded each time and not stored here.
2. **Rate decisions.** Are scores higher before rate increases than before cuts?

[Section 7 of the methodology](../docs/METHOD.md#7-validation) explains how to read the results.
