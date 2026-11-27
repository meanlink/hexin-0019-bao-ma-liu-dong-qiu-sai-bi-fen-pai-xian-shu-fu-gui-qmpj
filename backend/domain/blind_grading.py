"""盲测成绩的纯计算口径。

只依赖“预测 + 标签”两份等长快照，不读数据库表，因此：
- 改标后重算与首次发成绩走同一份代码；
- 成绩接口可以仅凭签发当时冻结的快照复算，结果与签发时刻逐位一致。
"""
from collections import OrderedDict

LABELS = ("normal", "contact_drift", "mapping_shift")


def confusion(pairs, labels=LABELS):
    """pairs: [(truth, guess), ...]，返回行=真实、列=预测的混淆矩阵。"""
    index = {name: i for i, name in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for truth, guess in pairs:
        matrix[index[truth]][index[guess]] += 1
    return matrix


def per_class_errors(matrix, labels=LABELS):
    """每个真实类别的错判数，并拆成错成了哪一类。"""
    result = OrderedDict()
    for i, name in enumerate(labels):
        total = sum(matrix[i])
        wrong = total - matrix[i][i]
        confused_as = {
            other: matrix[i][j]
            for j, other in enumerate(labels)
            if j != i and matrix[i][j]
        }
        result[name] = {
            "support": total,
            "errors": wrong,
            "confused_as": confused_as,
        }
    return result


def disagreement(a, b, labels=LABELS):
    """两块模型在哪些标本上给出不同结论，用于对比各判错什么。"""
    diffs = []
    for specimen in sorted(a):
        if a[specimen] != b[specimen]:
            diffs.append({"specimen": specimen, "lamp_only": a[specimen], "full_signal": b[specimen]})
    return diffs


def build_report(predictions, truths):
    """predictions: {model_code: {specimen: label}}；truths: {specimen: label}。

    只对在 truths 中且该模型已交预测的标本计分，保证“部分交齐”时也能看进度，
    但签发前会另行强制两套模型都交齐。
    """
    report = {"labels": list(LABELS), "models": {}}
    for model_code, guesses in predictions.items():
        scored = sorted(set(guesses) & set(truths))
        pairs = [(truths[s], guesses[s]) for s in scored]
        matrix = confusion(pairs)
        total_errors = sum(sum(matrix[i]) - matrix[i][i] for i in range(len(LABELS)))
        support = len(pairs)
        correct = support - total_errors
        report["models"][model_code] = {
            "scored_specimens": support,
            "correct": correct,
            "errors": total_errors,
            "accuracy": round(correct / support, 6) if support else None,
            "confusion_matrix": matrix,
            "per_class": per_class_errors(matrix),
        }
    if "lamp_only" in predictions and "full_signal" in predictions:
        report["model_disagreement"] = disagreement(
            predictions["lamp_only"], predictions["full_signal"]
        )
    return report
