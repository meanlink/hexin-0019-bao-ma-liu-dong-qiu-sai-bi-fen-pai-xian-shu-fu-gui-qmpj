"""赛前盲测对比的领域逻辑。

关键约束（与赛前约定逐条对应）：
1. 两套模型都不碰留作盲测的整组参考板——训练标本按 scan_group 整组剔除。
2. 盲标签在两套模型对全部盲板交齐预测前不可经接口读出。
3. 盲测中断后可续跑；重试命中已交预测直接跳过，绝不覆盖。
4. 班长改盲测标签和发成绩在同一事务提交：先落定新标签，再用原预测按新标签重算。
5. 成绩签发冻结当时的预测与标签快照，接口可脱离当前表状态按快照复算。
"""
import hashlib
import json
from itertools import groupby

from psycopg.types.json import Jsonb

from core.errors import DomainError

from . import blind_grading, blind_models
from .features import derive
from .patterns import test_patterns
from .reference_pack import LABELS

MODEL_CODES = tuple(blind_models.MODEL_SPECS)


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def digest(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


# ---------- 试验与盲板 ----------

def get_trial(conn, trial_id, lock=False):
    row = conn.execute(
        f"SELECT * FROM blind_trial WHERE id=%s {'FOR UPDATE' if lock else ''}",
        (trial_id,),
    ).fetchone()
    if row is None:
        raise DomainError(404, "unknown blind trial")
    return row


def create_trial(conn, name, holdout_groups):
    groups = sorted({int(g) for g in holdout_groups})
    if not groups:
        raise DomainError(422, "holdout requires at least one whole scan group")
    existing = {
        row[0] for row in conn.execute(
            "SELECT DISTINCT scan_group FROM reference_trace WHERE scan_group = ANY(%s)",
            (groups,),
        ).fetchall()
    }
    missing = [g for g in groups if g not in existing]
    if missing:
        raise DomainError(409, f"holdout groups absent from reference pack: {missing}")
    return conn.execute(
        "INSERT INTO blind_trial(name,holdout_groups) VALUES (%s,%s) RETURNING *",
        (name, groups),
    ).fetchone()


def blind_rows(conn, trial_id):
    return conn.execute(
        """
        SELECT r.specimen,r.scan_group,r.label,p.name,p.expected_mask,p.current_target_ma,
               r.first_mask,r.second_mask,r.settle_ms,r.current_ma
        FROM blind_trace AS r JOIN lamp_pattern AS p ON p.name=r.pattern_name
        WHERE r.trial_id=%s ORDER BY r.specimen, p.name
        """,
        (trial_id,),
    ).fetchall()


def specimen_features(rows):
    """把逐图案读数按标本折叠成特征行（与参考包 derive 同口径）。"""
    pattern_count = len({row["name"] for row in rows})
    out = []
    for _, entries in groupby(rows, key=lambda row: row["specimen"]):
        group = list(entries)
        if len(group) != pattern_count:
            raise DomainError(409, "blind specimen is missing fixture patterns")
        out.append((group[0]["specimen"], group[0]["label"], group[0]["scan_group"], derive(group)))
    return out


# ---------- 整组隔离的训练包 ----------

def training_pack(conn, holdout_groups):
    """非盲参考标本：凡 scan_group 落入留盲整组的，整组剔除。"""
    rows = conn.execute(
        """
        SELECT r.specimen,r.scan_group,r.label,p.name,p.expected_mask,p.current_target_ma,
               r.first_mask,r.second_mask,r.settle_ms,r.current_ma
        FROM reference_trace AS r JOIN lamp_pattern AS p ON p.name=r.pattern_name
        WHERE NOT (r.scan_group = ANY(%s))
        ORDER BY r.specimen, p.name
        """,
        (holdout_groups,),
    ).fetchall()
    pattern_count = len(test_patterns(conn))
    specimens, signature_rows = [], []
    for _, entries in groupby(rows, key=lambda row: row["specimen"]):
        group = list(entries)
        if len(group) != pattern_count:
            raise DomainError(409, "reference specimen does not contain a full pattern sweep")
        first = group[0]
        specimens.append((derive(group), first["label"], first["scan_group"]))
        signature_rows.append(dict(first))
    labels_seen = {label for _, label, _ in specimens}
    if len(specimens) < 36 or labels_seen != set(LABELS):
        raise DomainError(409, "holdout leaves too few training specimens or missing a fault label")
    return specimens, digest(signature_rows)


# ---------- 预测（可断点续跑、重试不覆盖） ----------

def prediction_progress(conn, trial_id):
    total = conn.execute(
        "SELECT count(DISTINCT specimen) AS n FROM blind_trace WHERE trial_id=%s",
        (trial_id,),
    ).fetchone()["n"]
    counts = {
        row["model_code"]: row["n"]
        for row in conn.execute(
            "SELECT model_code,count(*) AS n FROM blind_prediction WHERE trial_id=%s GROUP BY model_code",
            (trial_id,),
        ).fetchall()
    }
    return {
        "specimens": total,
        "submitted": {code: counts.get(code, 0) for code in MODEL_CODES},
        "complete": bool(total) and all(counts.get(code, 0) == total for code in MODEL_CODES),
    }


def run_predictions(conn, trial_id):
    """对每个 (模型, 盲板) 补齐缺失预测；已存在的一律不动。返回本次新交数量。"""
    trial = get_trial(conn, trial_id)
    rows = blind_rows(conn, trial_id)
    specimens = specimen_features(rows)
    if not specimens:
        raise DomainError(409, "blind trial has no sealed reference boards")

    pack, signature = training_pack(conn, trial["holdout_groups"])
    created = 0
    skipped = 0
    for code in MODEL_CODES:
        model, names = blind_models.train(pack, code)
        for specimen, _truth, _group, features in specimens:
            existing = conn.execute(
                "SELECT 1 FROM blind_prediction WHERE trial_id=%s AND model_code=%s AND specimen=%s",
                (trial_id, code, specimen),
            ).fetchone()
            if existing:
                skipped += 1  # 重试不覆盖已交预测
                continue
            label, probabilities = blind_models.predict_one(model, names, features)
            conn.execute(
                """
                INSERT INTO blind_prediction(trial_id,model_code,specimen,label,probabilities,reference_sha256)
                VALUES (%s,%s,%s,%s,%s,%s)
                ON CONFLICT (trial_id,model_code,specimen) DO NOTHING
                """,
                (trial_id, code, specimen, label, Jsonb(probabilities), signature),
            )
            created += 1
    return {"trial_id": trial_id, "new_predictions": created, "already_submitted": skipped,
            "progress": prediction_progress(conn, trial_id)}


# ---------- 揭标签 ----------

def reveal(conn, trial_id):
    trial = get_trial(conn, trial_id)
    progress = prediction_progress(conn, trial_id)
    if not progress["complete"]:
        raise DomainError(
            409,
            "labels stay sealed until both models submit every blind board; "
            f"progress={progress['submitted']}/{progress['specimens']}",
        )
    if trial["status"] != "revealed":
        conn.execute("UPDATE blind_trial SET status='revealed' WHERE id=%s", (trial_id,))
    return {"trial_id": trial_id, "status": "revealed", **progress}


def truths(conn, trial_id):
    """当前生效的盲标签（含已落定的改标）。"""
    rows = conn.execute(
        """
        SELECT DISTINCT ON (specimen) specimen, new_label AS label
        FROM blind_label_change WHERE trial_id=%s
        ORDER BY specimen, id DESC
        """,
        (trial_id,),
    ).fetchall()
    overrides = {row["specimen"]: row["label"] for row in rows}
    base = {
        row["specimen"]: row["label"]
        for row in conn.execute(
            "SELECT DISTINCT specimen,label FROM blind_trace WHERE trial_id=%s", (trial_id,)
        ).fetchall()
    }
    base.update(overrides)
    return base


def label_guard(conn, trial):
    """未揭标签前，任何会读出盲标签的接口都被拦下。"""
    if trial["status"] != "revealed":
        raise DomainError(403, "blind labels are sealed until predictions are complete")


def current_predictions(conn, trial_id):
    out = {code: {} for code in MODEL_CODES}
    for row in conn.execute(
        "SELECT model_code,specimen,label FROM blind_prediction WHERE trial_id=%s",
        (trial_id,),
    ).fetchall():
        out.setdefault(row["model_code"], {})[row["specimen"]] = row["label"]
    return out


# ---------- 改标签 + 发成绩（同一事务） ----------

def correct_label_and_issue(conn, trial_id, specimen, new_label, actor):
    """班长改盲测标签并同时发成绩：改标先落定，再用原预测按新标签重算。"""
    trial = get_trial(conn, trial_id, lock=True)
    if new_label not in LABELS:
        raise DomainError(422, f"label must be one of {LABELS}")

    current = truths(conn, trial_id)
    if specimen not in current:
        raise DomainError(404, "unknown blind specimen")
    if not prediction_progress(conn, trial_id)["complete"]:
        raise DomainError(409, "cannot grade before both models submit every blind board")
    label_guard(conn, trial)  # 交齐并揭盲后才允许谈成绩

    old_label = current[specimen]
    if old_label == new_label:
        raise DomainError(409, "relabel requires a different label")

    # 1) 改标先落定（留痕，原始标签保留在 blind_trace / 本变更表 old_label）。
    conn.execute(
        """
        INSERT INTO blind_label_change(trial_id,specimen,old_label,new_label,changed_by)
        VALUES (%s,%s,%s,%s,%s)
        """,
        (trial_id, specimen, old_label, new_label, actor),
    )

    # 2) 原预测不动，按新标签在同一事务内重算并签发快照。
    return _issue(conn, trial, actor)


def issue_grades(conn, trial_id, actor):
    trial = get_trial(conn, trial_id, lock=True)
    if not prediction_progress(conn, trial_id)["complete"]:
        raise DomainError(409, "cannot grade before both models submit every blind board")
    label_guard(conn, trial)
    return _issue(conn, trial, actor)


def _issue(conn, trial, actor):
    trial_id = trial["id"]
    pred_rows = conn.execute(
        """
        SELECT model_code,specimen,label,probabilities,reference_sha256
        FROM blind_prediction WHERE trial_id=%s ORDER BY model_code,specimen
        """,
        (trial_id,),
    ).fetchall()
    truth_map = truths(conn, trial_id)
    label_snapshot = [{"specimen": s, "label": truth_map[s]} for s in sorted(truth_map)]
    prediction_snapshot = [
        {
            "model_code": r["model_code"], "specimen": r["specimen"], "label": r["label"],
            "probabilities": r["probabilities"], "reference_sha256": r["reference_sha256"],
        }
        for r in pred_rows
    ]
    predictions = {}
    for r in pred_rows:
        predictions.setdefault(r["model_code"], {})[r["specimen"]] = r["label"]

    label_version = conn.execute(
        "SELECT coalesce(max(label_version),0)+1 AS v FROM blind_grade_issue WHERE trial_id=%s",
        (trial_id,),
    ).fetchone()["v"]
    report = blind_grading.build_report(predictions, truth_map)

    issue = conn.execute(
        """
        INSERT INTO blind_grade_issue
          (trial_id,issued_by,label_version,prediction_sha256,label_sha256,
           prediction_snapshot,label_snapshot,report)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
        RETURNING id,issued_at,label_version,prediction_sha256,label_sha256
        """,
        (
            trial_id, actor, label_version, digest(prediction_snapshot), digest(label_snapshot),
            Jsonb(prediction_snapshot), Jsonb(label_snapshot), Jsonb(report),
        ),
    ).fetchone()
    return {"issue_id": issue["id"], "trial_id": trial_id, "label_version": label_version,
            "prediction_sha256": issue["prediction_sha256"],
            "label_sha256": issue["label_sha256"], "report": report}


# ---------- 成绩复算 ----------

def get_issue(conn, issue_id):
    row = conn.execute("SELECT * FROM blind_grade_issue WHERE id=%s", (issue_id,)).fetchone()
    if row is None:
        raise DomainError(404, "unknown grade issue")
    return row


def recompute(conn, issue_id):
    """仅凭签发当时冻结的预测/标签快照复算，不看当前表状态。"""
    issue = get_issue(conn, issue_id)
    predictions = {}
    for item in issue["prediction_snapshot"]:
        predictions.setdefault(item["model_code"], {})[item["specimen"]] = item["label"]
    truths_snapshot = {item["specimen"]: item["label"] for item in issue["label_snapshot"]}
    recomputed = blind_grading.build_report(predictions, truths_snapshot)
    matches = digest(recomputed) == digest(issue["report"])
    return {
        "issue_id": issue_id,
        "trial_id": issue["trial_id"],
        "label_version": issue["label_version"],
        "stored_prediction_sha256": issue["prediction_sha256"],
        "stored_label_sha256": issue["label_sha256"],
        "recomputed_prediction_sha256": digest(issue["prediction_snapshot"]),
        "recomputed_label_sha256": digest(issue["label_snapshot"]),
        "report_matches_issuance": matches,
        "report": recomputed,
    }
