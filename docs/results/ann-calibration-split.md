# ANN calibration split correction

October 15, 2026. ANN timing and empirical mean-recall models now fit only explicit calibration rows. Evaluation query identities must be disjoint from calibration identities. Changing held-out timing or recall cannot change the fitted selector; a regression test verifies that invariant.

Earlier artifacts were development demonstrations whose ANN fit used their development result rows. Those historical reports are retained under `artifacts/development-history/`; they are not final held-out evidence. Legacy files remain readable with the explicit label `legacy_in_sample_development_results` rather than being relabeled as separate calibration.

Both pilot and full-corpus vector studies were rerun with 64 ANN calibration cases and 64 evaluation cases, using disjoint query-vector positions. Exact Flat alternatives and exhaustive IVF agree. These remain corpus-vector operator probes, not independent semantic relevance evaluation or final held-out template/parameter tests.

The live common planner uses `separate_ann_calibration` when that report field exists. It never silently falls back to evaluation rows when an explicitly supplied calibration list is empty. Empirical mean recall remains a calibration-set average and does not guarantee an individual query's recall. Fresh free-text query evaluation and broader robustness protocols remain project work.
