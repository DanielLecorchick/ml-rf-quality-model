# Data conventions

Keep RF inputs and generated outputs local. Follow the project's data-sharing permissions before distributing any source recording, label, or diagnostic.

| Local path | Contents |
|---|---|
| `raw/` and `extracted/` | PSWS downloads and their checksum sidecars, and extracted Digital RF files |
| `processed/` | Original dashboard CSV exports and derived window NPZs |
| `labels/` and `review/` | Direct decisions, reviewer metadata, generated galleries, and previews |
| `../results/` | Individual predictions, split memberships, model artifacts, stage-level diagnostics, and local SQLite histories |

All of these paths are ignored by Git. The reviewed CSVs and lab sources come from the project team. Use the input hashes in the [documentation index](../docs/README.md#observation-research) to identify the exact exports. Publish only reviewed aggregate tables and figures.

Window NPZ labels are `-1` unknown, `0` acceptable, and `1` poor. In dashboard exports, `target_usable=1` means usable and `target_usable=0` means not usable. Three-class exports use `label`, and the binary target is blank for `partially-usable`. Generated synthetic observations and synthetic window fixtures have construction labels. [Annotation guidelines](../docs/ANNOTATION_GUIDELINES.md)
