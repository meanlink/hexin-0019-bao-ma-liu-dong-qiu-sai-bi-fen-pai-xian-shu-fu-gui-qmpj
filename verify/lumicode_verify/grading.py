"""盲测评分纯函数，与 backend/domain/blind_grading.py 同口径。"""
from collections import OrderedDict

LABELS = ("normal", "contact_drift", "mapping_shift")


def confusion(pairs, labels=LABELS):
    index = {name: i for i, name in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for truth, guess in pairs:
        matrix[index[truth]][index[guess]] += 1
    return matrix


def per_class_errors(matrix, labels=LABELS):
    result = OrderedDict()
    for i, name in enumerate(labels):
        total = sum(matrix[i])
        wrong = total - matrix[i][i]
        result[name] = {
            "support": total,
            "errors": wrong,
            "confused_as": {
                other: matrix[i][j]
                for j, other in enumerate(labels)
                if j != i and matrix[i][j]
            },
        }
    return result


def disagreement(a, b):
    return [
        {"specimen": s, "lamp_only": a[s], "full_signal": b[s]}
        for s in sorted(a) if a[s] != b[s]
    ]


def build_report(predictions, truths):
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
