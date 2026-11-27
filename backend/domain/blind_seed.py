"""赛前盲测的留盲参考板。

留盲以整组（scan_group）为单位：这些组只进 blind_trace，绝不进 reference_trace，
因此两套模型的训练包天然看不到它们。盲标签随读数保存，但在预测交齐前接口不读出。
"""
from random import Random

from .blind_models import MODEL_SPECS
from .demo_bench import PATTERNS
from .demo_reference import make_specimen

# 留盲整组：训练参考包用组 1..12（见 demo_reference），盲测另起组号，杜绝任何重叠。
BLIND_GROUPS = (21, 22, 23, 24)
BLIND_LABELS = ("normal", "contact_drift", "mapping_shift")
TRIAL_NAME = "pre-match-blind"


def seed_blind(conn):
    rng = Random(77011)
    trial = conn.execute(
        "SELECT id FROM blind_trial WHERE name=%s", (TRIAL_NAME,)
    ).fetchone()
    if trial is None:
        trial = conn.execute(
            "INSERT INTO blind_trial(name,holdout_groups) VALUES (%s,%s) RETURNING id",
            (TRIAL_NAME, list(BLIND_GROUPS)),
        ).fetchone()
    trial_id = trial["id"]

    for code, (display_name, _features) in MODEL_SPECS.items():
        conn.execute(
            "INSERT INTO blind_model(code,display_name,feature_scope) VALUES (%s,%s,%s) "
            "ON CONFLICT (code) DO NOTHING",
            (code, display_name, code),
        )

    rows = []
    for group in BLIND_GROUPS:
        for label in BLIND_LABELS:
            # 每组每类两块盲板，标本号带 BLIND 前缀与训练标本显式区分。
            for trial_no in range(1, 3):
                specimen = f"BLIND-G{group:02}-{label}-{trial_no}"
                for (_specimen, _group, lab, pattern, first, second, settle, current) in \
                        make_specimen(group, label, trial_no, rng):
                    rows.append((trial_id, specimen, group, lab, pattern, first, second,
                                 settle, current))
    with conn.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO blind_trace
              (trial_id,specimen,scan_group,label,pattern_name,first_mask,second_mask,settle_ms,current_ma)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING
            """,
            rows,
        )
    return {"trial_id": trial_id, "blind_groups": list(BLIND_GROUPS), "specimens": len(rows) // len(PATTERNS)}
