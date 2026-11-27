"""赛前盲测的两套候选模型。

``full_signal`` 即现用模型：使用全部 10 个特征（含稳定时间、电流等模拟量）。
``lamp_only`` 只看灯段亮灭：保留由两次扫描掩码派生的 6 个灯段特征，
剔除稳定时间与电流，因此同一框架下两套模型的差异只来自输入特征。
"""
from functools import partial

import numpy as np
from sklearn.feature_selection import SelectKBest, VarianceThreshold, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.errors import DomainError

from .features import FEATURE_NAMES
from .reference_pack import LABELS

# 只描述灯段亮灭/重复翻转/左右排错位的特征；不含 settle/current 等模拟量。
LAMP_FEATURES = (
    "mask_missing", "mask_extra", "repeat_flip", "stable_mismatch",
    "left_bank_error", "right_bank_error",
)

MODEL_SPECS = {
    # code -> (展示名, 该模型可见的特征列)
    "lamp_only": ("lamp-only on/off segments", LAMP_FEATURES),
    "full_signal": ("current full-signal model", FEATURE_NAMES),
}


def scope_columns(scope):
    try:
        _, names = MODEL_SPECS[scope]
    except KeyError:
        raise DomainError(404, f"unknown blind model {scope}") from None
    return names


def project(rows, names):
    return np.array([[row[name] for name in names] for row in rows], dtype=float)


def pipeline(k):
    return Pipeline([
        ("variance", VarianceThreshold(threshold=0.0)),
        ("information", SelectKBest(partial(mutual_info_classif, random_state=19), k=k)),
        ("scale", StandardScaler()),
        ("linear", LogisticRegression(max_iter=600)),
    ])


def train(specimens, scope):
    """在非盲参考标本上拟合。specimens 为 (features, label, scan_group) 列表。"""
    names = scope_columns(scope)
    feature_rows, labels, _groups = zip(*specimens)
    if set(labels) != set(LABELS):
        raise DomainError(409, "blind holdout must not remove any fault label from training")
    x, y = project(feature_rows, names), np.array(labels)
    varied = int((np.var(x, axis=0) > 0).sum())
    if varied < 2:
        raise DomainError(409, "reference scans have too few varying signals")
    model = pipeline(min(5, varied)).fit(x, y)
    return model, names


def predict_one(model, names, features):
    x = project([features], names)
    label = str(model.predict(x)[0])
    probabilities = {
        str(key): round(float(value), 6)
        for key, value in zip(model.classes_, model.predict_proba(x)[0])
    }
    return label, probabilities


def describe(model, names):
    return {
        "selected_mutual_information": {
            str(feature): round(float(score), 5)
            for feature, score, chosen in zip(
                names,
                model.named_steps["information"].scores_,
                model.named_steps["information"].get_support(),
            )
            if chosen
        },
        "removed_constants": [
            name for name, kept in zip(names, model.named_steps["variance"].get_support()) if not kept
        ],
    }
