"""Answer-only EM/F1 with benchmark-specific HotpotQA categorical handling.

SearchQA follows upstream GraphSkillEvo's SQuAD-style metrics. HotpotQA follows
https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py for answer
normalization and yes/no/noanswer mismatches. Supporting-fact and joint scores
are deliberately not presented as answer-only EM/F1.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Sequence


def normalize_answer(text: str) -> str:
    # 按基准口径统一大小写、ASCII 标点、英文冠词和空白，而非进行语义等价判断。
    lowered = text.lower()
    without_punctuation = "".join(character for character in lowered if character not in string.punctuation)
    without_articles = re.sub(r"\b(a|an|the)\b", " ", without_punctuation)
    return " ".join(without_articles.split())


def extract_answer(text: str) -> str:
    """Match upstream SearchQA: last XML answer, otherwise last non-empty line."""
    # 只给抽取出的最终答案计分；多个 answer 标签时采用最后一个。
    matches = re.findall(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _validate_answers(answers: Sequence[str]) -> None:
    if isinstance(answers, str) or not answers or not all(isinstance(answer, str) for answer in answers):
        raise ValueError("Reference answers must be a non-empty sequence of strings")


def exact_match(prediction: str, answers: Sequence[str]) -> float:
    _validate_answers(answers)
    normalized = normalize_answer(prediction)
    # 多个参考答案是可接受别名：规范化后命中任意一个，EM 即为 1。
    return float(any(normalized == normalize_answer(answer) for answer in answers))


def f1_score(prediction: str, answers: Sequence[str], *, dataset: str = "searchqa") -> float:
    _validate_answers(answers)
    if dataset not in {"searchqa", "hotpotqa"}:
        raise ValueError(f"Unsupported dataset {dataset!r}")
    prediction_normalized = normalize_answer(prediction)
    prediction_tokens = prediction_normalized.split()
    scores = []
    categorical = {"yes", "no", "noanswer"}
    for answer in answers:
        reference_normalized = normalize_answer(answer)
        if dataset == "hotpotqa" and prediction_normalized != reference_normalized:
            # HotpotQA 的 yes/no/noanswer 不允许靠部分词重叠获得分数。
            if prediction_normalized in categorical or reference_normalized in categorical:
                scores.append(0.0)
                continue
        reference_tokens = reference_normalized.split()
        if not prediction_tokens or not reference_tokens:
            # 两侧均为空时 SearchQA 给 1；官方 HotpotQA 的空重叠仍给 0。
            scores.append(float(prediction_tokens == reference_tokens) if dataset == "searchqa" else 0.0)
            continue
        # Counter 交集对每个词取两侧频次的较小值，重复词不会被集合去重。
        overlap = sum((Counter(prediction_tokens) & Counter(reference_tokens)).values())
        if not overlap:
            scores.append(0.0)
            continue
        precision = overlap / len(prediction_tokens)
        recall = overlap / len(reference_tokens)
        # 多余预测词降低 precision，遗漏参考词降低 recall；F1 取二者调和平均。
        scores.append(2 * precision * recall / (precision + recall))
    # 与 EM 一样，参考别名取最佳匹配，不把多个别名的分数平均。
    return max(scores)


def evaluate(raw_output: str, answers: Sequence[str], *, dataset: str = "searchqa") -> dict[str, float | str]:
    answer = extract_answer(raw_output)
    return {
        "answer": answer,
        "em": exact_match(answer, answers),
        "f1": f1_score(answer, answers, dataset=dataset),
    }
