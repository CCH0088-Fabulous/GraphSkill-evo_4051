# 给单条问答的最终答案打分。复用上游 SearchQA 的抽取及评分规则，并保留 HotpotQA 的特殊答案规则。
# 运行状态和截断的计零策略由调用它的问答适配器处理。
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
    # 接收一个答案字符串，返回去英文冠词和标点、统一大小写和空白后的字符串。
    # 按基准口径统一大小写、ASCII 标点、英文冠词和空白，而非进行语义等价判断。
    lowered = text.lower()
    without_punctuation = "".join(character for character in lowered if character not in string.punctuation)
    without_articles = re.sub(r"\b(a|an|the)\b", " ", without_punctuation)
    return " ".join(without_articles.split())


def extract_answer(text: str) -> str:
    # 接收模型完整回复，返回最后一个完整答案标签的正文，无完整标签时取最后一个非空行。
    """Match upstream SearchQA: last XML answer, otherwise last non-empty line."""
    # 只给抽取出的最终答案计分；多个 answer 标签时采用最后一个。
    matches = re.findall(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _validate_answers(answers: Sequence[str]) -> None:
    # 检查参考答案是否为非空的字符串序列。合法时直接返回，非法输入抛出异常。
    if isinstance(answers, str) or not answers or not all(isinstance(answer, str) for answer in answers):
        raise ValueError("Reference answers must be a non-empty sequence of strings")


def exact_match(prediction: str, answers: Sequence[str]) -> float:
    # 接收预测答案与参考别名列表。归一化后完全命中任一别名就返回 1.0，否则返回 0.0。
    _validate_answers(answers)
    normalized = normalize_answer(prediction)
    # 多个参考答案是可接受别名：规范化后命中任意一个，EM 即为 1。
    return float(any(normalized == normalize_answer(answer) for answer in answers))


def f1_score(prediction: str, answers: Sequence[str], *, dataset: str = "searchqa") -> float:
    # 接收预测答案、参考别名列表和数据集名，逐个比较词频重叠，返回最高的答案 F1。
    # 这里的词按空白切分，与模型计费使用的文本单元有不同口径。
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
    # 接收原始回复、参考答案和数据集名，依次抽取答案并评分，返回答案、EM 和 F1。
    answer = extract_answer(raw_output)
    return {
        "answer": answer,
        "em": exact_match(answer, answers),
        "f1": f1_score(answer, answers, dataset=dataset),
    }
