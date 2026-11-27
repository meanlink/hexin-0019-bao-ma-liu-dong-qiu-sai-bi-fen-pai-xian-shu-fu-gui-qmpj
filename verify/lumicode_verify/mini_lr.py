"""纯标准库实现的三分类器，离线验证台专用。

与生产 sklearn 管线同构：列标准化（z-score）+ 多项逻辑回归（softmax、交叉熵、
梯度下降）。生产代码仍使用 sklearn，这里只用于在没有 numpy/sklearn 的环境里
端到端验证盲测业务规则，结论方向（谁更容易在哪一类判错）由数据可分性决定。
"""
import math
import random

LABELS = ("normal", "contact_drift", "mapping_shift")


def standardize_fit(rows):
    n = len(rows)
    dim = len(rows[0])
    means = [sum(r[j] for r in rows) / n for j in range(dim)]
    stds = []
    for j in range(dim):
        var = sum((r[j] - means[j]) ** 2 for r in rows) / n
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)  # 常数列不缩放
    return means, stds


def apply_scale(rows, means, stds):
    return [[(r[j] - means[j]) / stds[j] for j in range(len(means))] for r in rows]


class SoftmaxRegression:
    def __init__(self, epochs=400, lr=0.1, seed=19):
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.classes = list(LABELS)
        self.w = None
        self.b = None

    def _softmax(self, scores):
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        total = sum(exps)
        return [e / total for e in exps]

    def fit(self, x, y):
        rng = random.Random(self.seed)
        dim, k = len(x[0]), len(self.classes)
        self.w = [[rng.uniform(-0.05, 0.05) for _ in range(dim)] for _ in range(k)]
        self.b = [0.0] * k
        index = {c: i for i, c in enumerate(self.classes)}
        y_idx = [index[v] for v in y]
        for _ in range(self.epochs):
            gw = [[0.0] * dim for _ in range(k)]
            gb = [0.0] * k
            for row, true in zip(x, y_idx):
                probs = self._softmax([
                    sum(self.w[c][j] * row[j] for j in range(dim)) + self.b[c]
                    for c in range(k)
                ])
                for c in range(k):
                    err = probs[c] - (1.0 if c == true else 0.0)
                    gb[c] += err
                    for j in range(dim):
                        gw[c][j] += err * row[j]
            scale = self.lr / len(x)
            for c in range(k):
                self.b[c] -= scale * gb[c]
                for j in range(dim):
                    self.w[c][j] -= scale * gw[c][j]
        return self

    def predict_proba(self, row):
        k = len(self.classes)
        dim = len(self.w[0])
        probs = self._softmax([
            sum(self.w[c][j] * row[j] for j in range(dim)) + self.b[c]
            for c in range(k)
        ])
        return dict(zip(self.classes, probs))

    def predict(self, row):
        probs = self.predict_proba(row)
        return max(probs, key=probs.get)


class Model:
    """包装标准化 + softmax，接口对齐生产 blind_models.train/predict_one。"""
    def __init__(self, feature_names):
        self.names = list(feature_names)

    def fit(self, specimens):
        rows = [[s[0][name] for name in self.names] for s in specimens]
        labels = [s[1] for s in specimens]
        self.means, self.stds = standardize_fit(rows)
        x = apply_scale(rows, self.means, self.stds)
        self.clf = SoftmaxRegression().fit(x, labels)
        return self

    def predict_one(self, features):
        row = [(features[name] - self.means[j]) / self.stds[j]
               for j, name in enumerate(self.names)]
        probs = self.clf.predict_proba(row)
        label = max(probs, key=probs.get)
        return label, {k: round(v, 6) for k, v in probs.items()}
