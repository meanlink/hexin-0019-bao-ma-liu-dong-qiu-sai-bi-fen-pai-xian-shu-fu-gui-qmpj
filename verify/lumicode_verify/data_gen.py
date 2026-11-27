"""与生产 features.py / demo_bench.py / demo_reference.py 同口径的纯标准库移植。"""
from random import Random
from statistics import mean

FEATURE_NAMES = (
    "mask_missing", "mask_extra", "repeat_flip", "stable_mismatch",
    "left_bank_error", "right_bank_error", "settle_mean_ms", "settle_max_ms",
    "current_deviation_ma", "pattern_count",
)
LAMP_FEATURES = FEATURE_NAMES[:6]

PATTERNS = (
    ("blank", 0, 0),
    ("left-bank", 0x007F, 280),
    ("right-bank", 0x3F80, 281),
    ("edges", 0x2081, 120),
    ("alternating", 0x1555, 278),
    ("all-on", 0x3FFF, 562),
)
LABELS = ("normal", "contact_drift", "mapping_shift")


def derive(rows):
    missing, extra, repeat, stable, left, right, settling, currents = ([] for _ in range(8))
    for row in rows:
        expected = row["expected_mask"]
        first, second = row["first_mask"], row["second_mask"]
        errors = first ^ expected
        missing.append((expected & ~first).bit_count())
        extra.append((first & ~expected).bit_count())
        repeat.append((first ^ second).bit_count())
        stable.append((errors & (second ^ expected)).bit_count())
        left.append((errors & 0x7F).bit_count())
        right.append((errors >> 7).bit_count())
        settling.append(row["settle_ms"])
        currents.append(abs(row["current_ma"] - row["current_target_ma"]))
    values = (
        sum(missing), sum(extra), sum(repeat), sum(stable), sum(left), sum(right),
        mean(settling), max(settling), mean(currents), len(rows),
    )
    return dict(zip(FEATURE_NAMES, values))


def swap_lines(mask, index):
    left, right = 1 << index, 1 << (index + 7)
    if bool(mask & left) != bool(mask & right):
        return mask ^ (left | right)
    return mask


def make_pattern_rows(group, label, trial, rng, noise=0.0):
    """noise: 每个亮灯位独立被翻转的概率，模拟现场接触毛刺；并叠加模拟量抖动。

    灯段翻转对两套模型都是干扰；而 settle/current 的模拟量痕迹只有 full_signal
    能用，因此在有噪声时两模型会表现出不同的错判模式。
    """
    index = group % 2
    out = []

    def corrupt(mask):
        bits = mask.bit_length()
        result = mask
        for bit in range(bits):
            if rng.random() < noise:
                result ^= 1 << bit
        return result

    for name, mask, target in PATTERNS:
        first = second = mask
        settle = rng.randint(5, 11)
        current = max(0, target + rng.randint(-3, 3))
        if label == "mapping_shift":
            first = second = swap_lines(mask, index)
            settle += rng.randint(0, 2)
        elif label == "contact_drift" and mask:
            if name in {"left-bank", "alternating", "all-on"}:
                first = mask & ~(mask & -mask)
            else:
                second = mask & ~(mask & -mask)
            settle += rng.randint(11, 23)
            current = max(0, current - rng.randint(18, 39))
        if noise:
            first, second = corrupt(first), corrupt(second)
            settle = max(0, settle + rng.randint(-2, 2))
            current = max(0, current + rng.randint(-6, 6))
        out.append({"pattern_name": name, "expected_mask": mask, "current_target_ma": target,
                    "first_mask": first, "second_mask": second,
                    "settle_ms": settle, "current_ma": current})
    return out


def make_specimen(group, label, trial, rng, prefix, noise=0.0):
    rows = make_pattern_rows(group, label, trial, rng, noise)
    return {
        "specimen": f"{prefix}-G{group:02}-{label}-{trial}",
        "scan_group": group, "label": label, "rows": rows,
    }


def reference_specimens():
    # 训练参考件也带少量现场噪声，避免分类器只记住完全干净的合成信号。
    rng = Random(18031)
    return [
        make_specimen(group, label, trial, rng, "REF", noise=0.03)
        for group in range(1, 13)
        for label in LABELS
        for trial in range(3)
    ]


def blind_specimens(groups):
    # 盲板噪声更重，逼出两模型在灯段与模拟量依赖上的差异。
    rng = Random(77011)
    return [
        make_specimen(group, label, trial, rng, "BLIND", noise=0.08)
        for group in groups
        for label in LABELS
        for trial in range(1, 3)  # 每组每类两块盲板
    ]
