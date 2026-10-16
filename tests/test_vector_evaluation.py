import numpy as np

from evidence_planner.vector_evaluation import candidate_key, check_numpy, quality, route_summary


def test_independent_reference_rejects_bad_topk_and_metadata_leakage():
    scores = np.array([0.9, 0.8, 0.4, 0.1])
    ids = ["a", "b", "c", "d"]
    assert not check_numpy([{"id": "b", "score": 0.8}], scores, [1, 2], ids, 1)
    assert "ineligible_result" in check_numpy([{"id": "a", "score": 0.9}], scores, [1, 2], ids, 1)
    assert "independent_topk_boundary_disagreement" in check_numpy(
        [{"id": "c", "score": 0.4}], scores, [1, 2], ids, 1
    )
    assert "wrong_result_count" in check_numpy([], scores, [1, 2], ids, 1)
    assert "independent_score_disagreement" in check_numpy(
        [{"id": "b", "score": 0.99}], scores, [1, 2], ids, 1
    )


def test_duplicate_content_quality_does_not_replace_strict_id_recall():
    records = [{"id": "a", "content": "same"}, {"id": "b", "content": "same"}]
    result = quality(
        [{"id": "b", "score": 0.8}],
        [{"id": "a", "score": 0.8}],
        records,
        np.array([0.8, 0.8]),
        {"a": 0, "b": 1},
    )
    assert result["strict_id_recall"] == 0
    assert result["truth_content_coverage"] == 1
    assert result["boundary_score_recall"] == 1


def test_route_audit_uses_only_permitted_candidates_and_keeps_recall_misses():
    case = {
        "allowed": ["P05", "P08-all"],
        "selected": "P05",
        "target": 0.9,
        "selected_recall": 0.8,
        "alternatives_total_ms": {"P05": 2.0, "P08-all": 1.0, "P07-4": 0.1},
        "alternatives_search_ms": {"P05": 1.8, "P08-all": 0.8, "P07-4": 0.09},
        "estimated_ms": {"P05": 0.7, "P08-all": 1.0},
        "total_ms": {"median": 2.2},
        "planning_ms": {"median": 0.2},
    }
    result = route_summary([case])
    assert result["fastest_permitted"] == {"P08-all": 1}
    assert result["execution_plus_hydration_regret"]["median"] == 2
    assert result["selected_per_query_recall_below_calibration_mean_target"] == 1
    assert candidate_key({"plan": "P08", "parameters": {"nprobe": 64}}, 64) == "P08-all"
    assert candidate_key({"plan": "P07", "parameters": {"nprobe": 4, "ef_search": 16}}, 64) == "P07-4"
