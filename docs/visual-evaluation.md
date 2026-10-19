# Visual evidence evaluation

1. Inventory charts in the published 100-paper corpus. Freeze 32 chart candidates, balanced by chart type with at most one per paper, before measuring answers. Keep the selection and rejection ledger.
2. Draft one natural-language, image-dependent question per crop and check its reference against the image in a separate call. Reject ambiguous or caption-only questions; do not replace failures to improve scores. This is automated reference checking, not human gold.
3. Freeze accepted questions as `visual_chart` with subcategories. Run the unchanged engine and passage-only RAG once on identical question text. Neither receives reference answers or region hints. Report correctness, image retrieval/use, latency, and inference cost separately.
4. Capture actual database operations. Replay each eligible route twice with one second idle before each execution and reversed order in round two. Check output agreement, estimation error, fastest-route selection, and route distribution. Do not retrain on these test outcomes or force route variety.
5. Save JSON and a readable text report; commit the harness, frozen questions, and results. Existing evaluations stay unchanged. Architecture diagrams and exact chart digitization are outside this first visual category.
