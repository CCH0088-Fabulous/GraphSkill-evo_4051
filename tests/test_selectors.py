"""The original failure selector remains comparable to the inspected baseline."""

import random

import pytest

from repro.selectors import OriginalFailureSelector, get_selector, register_selector


def test_original_policy_matches_seeded_upstream_sampling():
    rows = [{"id": str(i), "hard": int(i % 3 == 0)} for i in range(20)]
    expected = random.Random(42).sample([row for row in rows if row["hard"] < 1e-9], 5)
    assert OriginalFailureSelector().select(rows, k=5, seed=42) == expected
    assert len(OriginalFailureSelector().select(rows, k=100, seed=42)) == 13
    assert get_selector("original").select(rows, k=0, seed=42) == []


def test_failure_policy_requires_scores_and_unknown_policies_fail():
    with pytest.raises(ValueError, match="score"):
        OriginalFailureSelector().select([{"id": "a"}], k=1, seed=42)
    with pytest.raises(ValueError, match="Unknown failure selector"):
        get_selector("missing_policy")


def failures():
    repeated = "Which team won the cup?"
    questions = [repeated] * 5 + ["Where was the poet born?", repeated]
    return [
        dict(id=str(i), em=0, split="train", question=q, status="ok", predicted_answer="x", f1=0)
        for i, q in enumerate(questions)
    ]


def test_recovered_two_by_two_policies_isolate_both_components():
    rows = failures()
    rows[6]["f1"] = 0.4
    rows.append(dict(rows[0], id="correct", em=1))

    def pick(name):
        return [r["id"] for r in get_selector(name).select(rows, k=3, seed=4)]

    assert pick("original") == ["1", "2", "0"]
    # Cover the new signal even though its question duplicates the first one.
    assert pick("ablation") == ["1", "6", "2"]
    # With type coverage disabled, choose the different question first.
    assert pick("lexical_only") == ["1", "5", "2"]
    assert pick("improved") == ["1", "6", "5"]
    assert pick("improved") == pick("improved")


@pytest.mark.parametrize("name", ["improved", "ablation", "lexical_only"])
def test_sparse_pool_preserves_original_order_and_rejects_nontraining(name):
    selector = get_selector(name)
    rows = failures()[:2]
    assert selector.select(rows, k=3, seed=20) == get_selector("original").select(rows, k=3, seed=20)
    assert selector.select([], k=3, seed=0) == []
    assert selector.select([{"split": "val"}], k=0, seed=0) == []
    with pytest.raises(ValueError, match="training"):
        selector.select([dict(rows[0], split="test")], k=1, seed=0)


def test_registering_twice_or_with_a_bad_name_is_rejected():

    with pytest.raises(ValueError, match="already registered"):
        register_selector("improved", get_selector("ablation"))
    with pytest.raises(ValueError, match="lowercase"):
        register_selector("Bad-Name", get_selector("original"))
    with pytest.raises(TypeError, match="select"):
        register_selector("no_select", object())
