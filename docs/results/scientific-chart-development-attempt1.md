# Scientific chart development attempt 1

The first four-figure development run saved Qwen and Gemma results for WebSight, then terminated with an OpenMP duplicate-runtime initialization error while loading local DePlot. Importing the shared atomic-publication helper also imported FAISS into the same Python process as PyTorch. No unsafe duplicate-runtime override was used. The partial artifact and initial frozen settings are retained. No evaluation predictions ran.

The corrected development runner will use a local standard-library-only atomic JSON writer so the chart process never imports the vector indexing stack. This is a runtime isolation repair, not selection based on answer accuracy. All four images and all three methods remain in the rerun.
