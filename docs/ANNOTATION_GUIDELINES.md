# RF quality annotation guidelines

First specify the scientific use, expected reference transmitter and frequency, and minimum coverage and signal criteria for that use. Review the time series, spectrogram, acquisition gaps, and nearby context together. Propagation, transmitter schedules, time of day, and site calibration can explain a weak line or a Doppler shift.

| Decision | Generic window review CSV | Dashboard observation CSV |
|---|---|---|
| Acceptable for the stated use | `label=0` | `target_usable=1`, `label=usable` |
| Usable with observed degradation | Apply the window's binary usability rule and record the degradation as evidence | Three-class exports use `label=partially-usable` with blank `target_usable` |
| Unusable for the stated use | `label=1` | `target_usable=0`, `label=not-usable` |
| Ambiguous or insufficient evidence | Leave `label` blank | Keep undecided in the review record and exclude from the binary export |

Use poor quality for a defect that compromises the intended analysis, such as substantial missing samples, destructive interference, severe clipping, receiver malfunction, or known acquisition failure. Record the defect type and the evidence behind the decision. Note any alternate propagation or transmitter explanation and retain a traceable pointer to the waveform, gap report, or spectrogram.

## Window review

Run `rf-quality review-gallery --data data/processed/psws.npz --out data/review`, open `data/review/index.html`, and export `review.csv`. The gallery samples stations in round-robin order using a seed. For a spreadsheet workflow, use `rf-quality label-template`. The audited window-review schema uses the explicit label `uncertain` for ambiguous decisions. Pass those provenance-bound reviews to `psws-build --reviews` to verify window identity, I/Q checksum, reviewer, UTC time, and rationale. For generic datasets, `rf-quality apply-labels` merges using `window_id`. Blank entries leave the previous label intact, so start from the unlabeled NPZ when re-adjudicating ambiguous windows. [Audited review contract](PSWS_INGESTION.md#window-contract)

## Independent validation

- Sample across site, frequency, date, and defect type, and reserve an independently reviewed final test set. Preserve raw review decisions before adjudication.
- Have at least two human reviewers independently label a common subset and the final test set. Record agreement, disagreement, ambiguous cases, and adjudication. Keep reviewer provenance and rationale available for audit.
- Treat assistant-reviewed labels as provisional. Retain their provenance and send them for independent human adjudication. Measure agreement on the same observations to compare label sources.
- Apply decisions to the individual windows reviewed. Preserve dashboard observation labels and acquisition gaps in the audit record.
