"""Compare matched selections, including prompt order when membership cannot change."""

import random

import pytest

from repro.selectors import get_selector, register_selector


def failures():
    questions = ["Which team won the cup?"] * 5 + ["Where was the poet born?", "When did the war end?"]
    return [
        dict(id=str(i), em=0, split="train", question=q, status="ok", predicted_answer="a", f1=0)
        for i, q in enumerate(questions)
    ]


def test_selection_and_ablation_change_only_the_intended_rules():
    rows = failures()
    rows[6]["f1"] = 0.4
    rows.append(dict(rows[0], id="correct", em=1))

    def pick(name):
        return get_selector(name).select(rows, k=3, seed=4)

    assert pick("original") == random.Random(4).sample(rows[:-1], 3)
    full, ablated = pick("improved"), pick("ablation")
    assert full[0] is ablated[0] is pick("original")[0]
    assert full[1] is ablated[1] is rows[6]
    assert full[2] is rows[5] and ablated[2]["question"] == rows[0]["question"]
    assert pick("improved") == full


@pytest.mark.parametrize("policy", ["ablation", "improved"])
def test_sparse_pool_preserves_order_and_rejects_nontraining_feedback(policy):
    selector = get_selector(policy)
    rows = failures()[:2]
    assert selector.select(rows, k=3, seed=20) == get_selector("original").select(rows, k=3, seed=20)
    assert selector.select([], k=3, seed=0) == []
    assert selector.select([{"split": "val"}], k=0, seed=1) == []
    with pytest.raises(ValueError, match="training"):
        selector.select([dict(rows[0], split="test")], k=1, seed=0)


def test_registry_and_required_scores():
    with pytest.raises(ValueError, match="score"):
        get_selector("original").select([{"id": "a"}], k=1, seed=0)
    with pytest.raises(ValueError, match="already registered"):
        register_selector("improved", get_selector("ablation"))
    with pytest.raises(ValueError, match="lowercase"):
        register_selector("Bad-Name", get_selector("original"))
    with pytest.raises(TypeError, match="select"):
        register_selector("no_select", object())
