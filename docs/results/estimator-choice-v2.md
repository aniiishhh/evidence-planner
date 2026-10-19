# Estimator route-choice results

This is an offline replay of the captured database operations from the 295-question collection. It measures physical route choice and execution time, not a new LLM answer-accuracy run.

Selected model: **context_calibrated_prior_log** (correction strength 1.0). Prediction target: local DB execution, evidence materialization, and result assembly. LLM/network and planning time are excluded.

The deployed candidate keeps the established route ordering. It learns one shared correction from query/source context and recent activity, so all eligible routes are scaled equally. **Timing prediction improves; fastest-route accuracy is preserved, not increased.**

## Protocol

All 671 captured DB dispatches from the 295-question evaluation, including auxiliary work; plus separately labeled physical coverage probes. Source-scope groups use a fixed 60/20/20 hash split; broad requests are grouped by original question, not held-out papers. Identical programs never cross splits. Two randomized warm measurements per route; seven stable-hash cases per split/family also get one second idle before each route (outside timers). No QA grades, forced routes, or timing retries.

Initial absolute/relative candidates failed the activation gate and were preserved. Route-changing corrections also failed to generalize. Final context calibration preserves prior ordering; all candidates use one shared activity snapshot as production does. The same held-out fold is reused for development assessment; a separate forward audit supplies fresh timing validation.

Activity features are aligned to one snapshot per operation when comparing routes, matching production planning. Full-replay numbers describe a local physical replay, not the four-worker LLM evaluation. The old 2.07× concurrent-run prediction factor is not a controlled baseline for this experiment.

Held-out means excluded from fitting the new calibrator. The retained prior may have seen these papers or physical coverage probes during earlier training; this is not a blind test of the entire model.

Training and tuning measurements contribute to the full-replay totals. Held-out results are reported separately. The corpus and indexes are already resident; these are not cold-start, concurrent-batch, or unseen-corpus results.

| Split | Operation/state cases | Source/question groups | Eligible-route observations |
| --- | ---: | ---: | ---: |
| train | 402 | 64 | 891 |
| tune | 163 | 25 | 371 |
| test | 202 | 32 | 469 |

## Route choice and timing prediction

| Collection | Model | Fastest route | Within 20% of fastest | Median prediction factor | Within 2× of actual | p95 slowdown vs fastest |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Full QA replay, warm (includes train/tune) | before | 635/670 (94.8%) | 652/670 (97.3%) | 1.27× | 606/670 (90.4%) | 1.00× |
| Full QA replay, warm (includes train/tune) | after | 635/670 (94.8%) | 652/670 (97.3%) | 1.11× | 650/670 (97.0%) | 1.00× |
| Held-out QA, warm | before | 158/163 (96.9%) | 160/163 (98.2%) | 1.29× | 138/163 (84.7%) | 1.00× |
| Held-out QA, warm | after | 158/163 (96.9%) | 160/163 (98.2%) | 1.12× | 156/163 (95.7%) | 1.00× |
| Held-out QA + coverage, both states | before | 189/202 (93.6%) | 194/202 (96.0%) | 1.28× | 173/202 (85.6%) | 1.07× |
| Held-out QA + coverage, both states | after | 189/202 (93.6%) | 194/202 (96.0%) | 1.14× | 192/202 (95.0%) | 1.07× |
| Held-out after pause | before | 14/21 (66.7%) | 16/21 (76.2%) | 1.32× | 19/21 (90.5%) | 1.66× |
| Held-out after pause | after | 14/21 (66.7%) | 16/21 (76.2%) | 1.37× | 20/21 (95.2%) | 1.66× |
| Separate physical coverage, warm | before | 31/33 (93.9%) | 32/33 (97.0%) | 1.27× | 30/33 (90.9%) | 1.00× |
| Separate physical coverage, warm | after | 31/33 (93.9%) | 32/33 (97.0%) | 1.52× | 27/33 (81.8%) | 1.00× |

Prediction factor is max(predicted/actual, actual/predicted); 1× is perfect. Fastest means the lowest measured median among equivalent eligible alternatives. Near ties can change the exact-fastest count without a meaningful speed difference.

Route-choice accuracy is unchanged by the deployed calibration. Rare expensive misses remain: on the calibration-held-out mixture, selected routes total 2692.5 ms versus 1372.0 ms for the measured fastest alternatives. High near-fastest counts do not imply a small aggregate latency penalty. Pause-state and hybrid coverage remain weaker; median calibration quality does not establish improved selection.

## Full QA replay by category (warm)

Includes auxiliary catalog/compiler operations and training/tuning examples. Counts are operations, not questions.

| Category | Operations | Fastest before → after | Within 20% before → after | Prediction factor before → after |
| --- | ---: | ---: | ---: | ---: |
| figure_context | 188 | 185/188 (98.4%) → 185/188 (98.4%) | 187/188 (99.5%) → 187/188 (99.5%) | 1.23× → 1.10× |
| method | 250 | 245/250 (98.0%) → 245/250 (98.0%) | 248/250 (99.2%) → 248/250 (99.2%) | 1.28× → 1.11× |
| multi_source | 24 | 22/24 (91.7%) → 22/24 (91.7%) | 23/24 (95.8%) → 23/24 (95.8%) | 1.38× → 1.20× |
| numerical | 72 | 57/72 (79.2%) → 57/72 (79.2%) | 62/72 (86.1%) → 62/72 (86.1%) | 1.22× → 1.20× |
| pilot_control | 52 | 46/52 (88.5%) → 46/52 (88.5%) | 50/52 (96.2%) → 50/52 (96.2%) | 1.37× → 1.14× |
| planner_extension | 30 | 29/30 (96.7%) → 29/30 (96.7%) | 30/30 (100.0%) → 30/30 (100.0%) | 1.67× → 1.13× |
| visual_chart | 54 | 51/54 (94.4%) → 51/54 (94.4%) | 52/54 (96.3%) → 52/54 (96.3%) | 1.28× → 1.10× |

## Route distribution

| Route | Full QA before | Full QA after | Measured fastest | Held-out both states after |
| --- | ---: | ---: | ---: | ---: |
| N_SCAN | 0 | 0 | 0 | 0 |
| N_POST | 21 | 21 | 30 | 8 |
| N_ORDER | 56 | 56 | 47 | 15 |
| P05 | 482 | 482 | 468 | 114 |
| P06 | 100 | 100 | 114 | 44 |
| P05_POST | 11 | 11 | 11 | 16 |
| P05_SCAN | 0 | 0 | 0 | 0 |
| P06_POST | 0 | 0 | 0 | 5 |
| P06_SCAN | 0 | 0 | 0 | 0 |

## Fresh forward timing check

Ten stable-hash distinct questions per physical family from the source-held-out partition; warm two repetitions and post-one-second-pause one repetition per eligible route in randomized order. A single prospective check after the model was chosen, no refit or timing retries. Same corpus/programs, fresh timings; not new unseen-paper QA.

| State | Model | Fastest route | Within 20% | Median prediction factor | Within 2× |
| --- | --- | ---: | ---: | ---: | ---: |
| all | before | 41/60 (68.3%) | 47/60 (78.3%) | 1.45× | 49/60 (81.7%) |
| all | after | 41/60 (68.3%) | 47/60 (78.3%) | 1.37× | 49/60 (81.7%) |
| warm | before | 25/30 (83.3%) | 28/30 (93.3%) | 1.45× | 23/30 (76.7%) |
| warm | after | 25/30 (83.3%) | 28/30 (93.3%) | 1.32× | 23/30 (76.7%) |
| idle | before | 16/30 (53.3%) | 19/30 (63.3%) | 1.46× | 26/30 (86.7%) |
| idle | after | 16/30 (53.3%) | 19/30 (63.3%) | 1.37× | 26/30 (86.7%) |

All 60 operation/state outputs agreed with saved evidence. Fresh observations were not used to fit or select the candidate. Paused route selection remains weak.


Distribution follows cost estimates, with no route quotas or rotation. A route can remain uncommon when its competitors are faster on this question mix.

## Output correctness and deployment

Equivalent outputs agreed for **765** successful operation/state cases. Refused cases: **2**. No source values, query compiler, embeddings, or answer model changed.

Activated the compatible model after 181 runtime checks. Median complete planning time: **0.92 ms**; p95: **12.26 ms**. Planning can exceed execution on tiny operations.

## Limitations and reproduction

Two randomized warm observations per eligible route; pause probes use one observation per route. Paused samples are noisier and do not establish cold-cache behavior. Broad probes reuse saved document vectors and are physical coverage tests, not new natural-language QA. The 295-question answer scores remain the saved answer evaluation; equivalent outputs support preservation but are not a fresh synthesis evaluation.

Candidate selection uses tuning groups only; test timings do not fit or choose the model. The activation gate checks held-out near-fastest choices, summed execution time, and prediction error. There are no latency-dependent retries or test-driven hyperparameter changes.

Run `scripts/improve_estimator_v2.py measure`, `train`, then `activate` with the saved generation. The script requires the captured QA operations/vectors and preserved baseline model under `artifacts/revamp/estimator-choice-v2/`. Raw samples and per-operation checks stay there. This report can be regenerated with `scripts/report_estimator_choice_v2.py` without inference.

Successful QA dispatches replayed: 670. Questions with no captured database dispatch cannot receive a physical estimator score.
