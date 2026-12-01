# Experiment configuration

- [example_grid.json](example_grid.json) is a window-model grid consumed by `rf-quality train --grid-file configs/example_grid.json`. For each model, the CLI records the selected parameters, validation threshold, and exact split in its output. [Window evaluation](../docs/EVALUATION.md)
- [psws-w7lux-185810.json](psws-w7lux-185810.json) binds the pinned public archive, observation identity, sample rate, nominal band, and physical site. Supply it with `rf-quality psws-build --observation-map`. [PSWS ingestion](../docs/PSWS_INGESTION.md)
