# RF quality annotation guidelines

First specify the scientific use, expected reference transmitter and frequency, and minimum coverage and signal criteria for that use. Review the time series, spectrogram, acquisition gaps, and nearby context together. Propagation, transmitter schedules, time of day, and site calibration can explain a weak line or a Doppler shift.

| Decision | Window review CSV | Dashboard observation CSV |
|---|---|---|
| Acceptable for the stated use | `label=0` | `target_usable=1`, `label=usable` |
| Unusable for the stated use | `label=1` | `target_usable=0`, `label=not-usable` |
| Ambiguous or insufficient evidence | Leave `label` blank | Keep undecided in the review record and exclude from the binary export |

Use poor quality for a defect that compromises the intended analysis, such as substantial missing samples, destructive interference, severe clipping, receiver malfunction, or known acquisition failure. Record the defect type and the evidence behind the decision. Note any alternate propagation or transmitter explanation and retain a traceable pointer to the waveform, gap report, or spectrogram.

## Window review

Run `rf-quality review-gallery --data data/processed/psws.npz --out data/review`, open `data/review/index.html`, and export `review.csv`. The gallery samples stations in round-robin order using a seed. For a spreadsheet workflow, use `rf-quality label-template`. Merge via `rf-quality apply-labels` using `window_id`. Blank entries leave the previous label intact, so start from the unlabeled NPZ when re-adjudicating ambiguous windows. Keep reviewer identity, timestamps, rationale and source references with the review records.

## Independent validation

- Sample across site, frequency, date, and defect type, and reserve an independently reviewed final test set. Preserve raw review decisions before adjudication.
- Have at least two human reviewers independently label a common subset and the final test set. Record agreement, disagreement, ambiguous cases, and adjudication. Keep reviewer provenance and rationale available for audit.
- Treat assistant-reviewed labels as provisional. Retain their provenance and send them for independent human adjudication. Measure agreement on the same observations to compare label sources.
- Define a policy for propagating a dashboard observation decision to windows. Review a sample of constituent windows before using observation labels as weak window labels. Record missing intervals separately because the build pipeline omits unreadable windows.
