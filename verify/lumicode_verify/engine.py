"""sqlite 版盲测引擎，规则与 backend/domain/blind_trial.py 逐条对齐。

只使用标准库，用于在无 Postgres/sklearn 的环境端到端验证：
整组隔离、断点续跑/重试不覆盖、交齐才揭标签、改标与发成绩同事务、按快照复算。
"""
import hashlib
import json
import sqlite3

from . import data_gen
from .mini_lr import LABELS, Model

MODEL_SPECS = {
    "lamp_only": data_gen.LAMP_FEATURES,
    "full_signal": data_gen.FEATURE_NAMES,
}
MODEL_CODES = tuple(MODEL_SPECS)
BLIND_GROUPS = (21, 22, 23, 24)


class DomainError(Exception):
    def __init__(self, status, detail):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()


SCHEMA = """
CREATE TABLE blind_trial (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    holdout_groups TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'sealed' CHECK (status IN ('sealed','revealed'))
);
CREATE TABLE blind_trace (
    trial_id INTEGER NOT NULL,
    specimen TEXT NOT NULL,
    scan_group INTEGER NOT NULL,
    label TEXT NOT NULL,
    pattern_name TEXT NOT NULL,
    first_mask INTEGER NOT NULL,
    second_mask INTEGER NOT NULL,
    settle_ms INTEGER NOT NULL,
    current_ma INTEGER NOT NULL,
    PRIMARY KEY (trial_id, specimen, pattern_name)
);
CREATE TABLE blind_prediction (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trial_id INTEGER NOT NULL,
    model_code TEXT NOT NULL,
    specimen TEXT NOT NULL,
    label TEXT NOT NULL,
    probabilities TEXT NOT NULL,
    UNIQUE (trial_id, model_code, specimen)
);
CREATE TABLE blind_label_change (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trial_id INTEGER NOT NULL,
    specimen TEXT NOT NULL,
    old_label TEXT NOT NULL,
    new_label TEXT NOT NULL,
    changed_by TEXT NOT NULL
);
CREATE TABLE blind_grade_issue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trial_id INTEGER NOT NULL,
    issued_by TEXT NOT NULL,
    label_version INTEGER NOT NULL,
    prediction_sha256 TEXT NOT NULL,
    label_sha256 TEXT NOT NULL,
    prediction_snapshot TEXT NOT NULL,
    label_snapshot TEXT NOT NULL,
    report TEXT NOT NULL
);
"""


class Engine:
    def __init__(self):
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.reference = data_gen.reference_specimens()
        self._seed()

    def _seed(self):
        groups = list(BLIND_GROUPS)
        cur = self.conn.execute(
            "INSERT INTO blind_trial(name,holdout_groups,status) VALUES (?,?, 'sealed')",
            ("pre-match-blind", json.dumps(groups)),
        )
        trial_id = cur.lastrowid
        blind = data_gen.blind_specimens(groups)
        for spec in blind:
            for r in spec["rows"]:
                self.conn.execute(
                    """INSERT INTO blind_trace
                       (trial_id,specimen,scan_group,label,pattern_name,first_mask,second_mask,
                        settle_ms,current_ma) VALUES (?,?,?,?,?,?,?,?,?)""",
                    (trial_id, spec["specimen"], spec["scan_group"], spec["label"],
                     r["pattern_name"], r["first_mask"], r["second_mask"],
                     r["settle_ms"], r["current_ma"]),
                )
        self.conn.commit()
        self.trial_id = trial_id

    # ---- 整组隔离训练包 ----
    def training_pack(self, holdout):
        blocked = set(holdout)
        pack = []
        for spec in self.reference:
            if spec["scan_group"] in blocked:
                continue
            pack.append((data_gen.derive(spec["rows"]), spec["label"], spec["scan_group"]))
        if {p[1] for p in pack} != set(LABELS):
            raise DomainError(409, "holdout removed a fault label from training")
        return pack

    def _blind_specimens(self):
        rows = self.conn.execute(
            "SELECT DISTINCT specimen,scan_group FROM blind_trace WHERE trial_id=? ORDER BY specimen",
            (self.trial_id,),
        ).fetchall()
        pattern_meta = {name: (mask, target) for name, mask, target in data_gen.PATTERNS}
        result = []
        for r in rows:
            pattern_rows = []
            for pr in self.conn.execute(
                "SELECT * FROM blind_trace WHERE trial_id=? AND specimen=? ORDER BY pattern_name",
                (self.trial_id, r["specimen"]),
            ).fetchall():
                d = dict(pr)
                d["expected_mask"], d["current_target_ma"] = pattern_meta[pr["pattern_name"]]
                pattern_rows.append(d)
            truth = self.conn.execute(
                "SELECT label FROM blind_trace WHERE trial_id=? AND specimen=? LIMIT 1",
                (self.trial_id, r["specimen"]),
            ).fetchone()["label"]
            result.append((r["specimen"], truth, r["scan_group"], data_gen.derive(pattern_rows)))
        return result

    # ---- 进度 ----
    def progress(self):
        total = self.conn.execute(
            "SELECT count(DISTINCT specimen) n FROM blind_trace WHERE trial_id=?", (self.trial_id,)
        ).fetchone()["n"]
        counts = {code: 0 for code in MODEL_CODES}
        for r in self.conn.execute(
            "SELECT model_code,count(*) n FROM blind_prediction WHERE trial_id=? GROUP BY model_code",
            (self.trial_id,),
        ).fetchall():
            counts[r["model_code"]] = r["n"]
        return {"specimens": total, "submitted": counts,
                "complete": bool(total) and all(counts[c] == total for c in MODEL_CODES)}

    # ---- 断点续跑、重试不覆盖 ----
    def run_predictions(self, fail_after=None):
        """每条预测独立持久化（对应生产逐条 ON CONFLICT DO NOTHING）。

        fail_after 插满指定条数后模拟中断：已交预测保留，进程重启后续跑只补缺口，
        且对已交预测一律跳过、绝不覆盖。
        """
        trial = self.conn.execute(
            "SELECT * FROM blind_trial WHERE id=?", (self.trial_id,)
        ).fetchone()
        holdout = json.loads(trial["holdout_groups"])
        pack = self.training_pack(holdout)
        blind = self._blind_specimens()
        models = {code: Model(names).fit(pack) for code, names in MODEL_SPECS.items()}
        created = skipped = 0
        interrupted = False
        for code in MODEL_CODES:
            for specimen, _truth, _group, features in blind:
                exists = self.conn.execute(
                    "SELECT 1 FROM blind_prediction WHERE trial_id=? AND model_code=? AND specimen=?",
                    (self.trial_id, code, specimen),
                ).fetchone()
                if exists:
                    skipped += 1
                    continue
                label, probs = models[code].predict_one(features)
                with self.conn:  # 每条独立提交，中断时已交预测不丢
                    self.conn.execute(
                        """INSERT INTO blind_prediction(trial_id,model_code,specimen,label,probabilities)
                           VALUES (?,?,?,?,?)
                           ON CONFLICT (trial_id,model_code,specimen) DO NOTHING""",
                        (self.trial_id, code, specimen, label, json.dumps(probs)),
                    )
                created += 1
                if fail_after is not None and created >= fail_after:
                    interrupted = True
                    break
            if interrupted:
                break
        return {"interrupted": interrupted, "new_predictions": created,
                "already_submitted": skipped, "progress": self.progress()}

    # ---- 揭标签 ----
    def reveal(self):
        if not self.progress()["complete"]:
            raise DomainError(403, "labels stay sealed until both models submit every blind board")
        self.conn.execute("UPDATE blind_trial SET status='revealed' WHERE id=?", (self.trial_id,))
        self.conn.commit()
        return {"status": "revealed", **self.progress()}

    def _status(self):
        return self.conn.execute(
            "SELECT status FROM blind_trial WHERE id=?", (self.trial_id,)
        ).fetchone()["status"]

    def label_guard(self):
        if self._status() != "revealed":
            raise DomainError(403, "blind labels are sealed until predictions are complete")

    def truths(self):
        base = {
            r["specimen"]: r["label"]
            for r in self.conn.execute(
                "SELECT DISTINCT specimen,label FROM blind_trace WHERE trial_id=?", (self.trial_id,)
            ).fetchall()
        }
        latest = {}
        for r in self.conn.execute(
            "SELECT specimen,new_label FROM blind_label_change WHERE trial_id=? ORDER BY id",
            (self.trial_id,),
        ).fetchall():
            latest[r["specimen"]] = r["new_label"]
        base.update(latest)
        return base

    def current_predictions(self):
        out = {c: {} for c in MODEL_CODES}
        for r in self.conn.execute(
            "SELECT model_code,specimen,label FROM blind_prediction WHERE trial_id=?",
            (self.trial_id,),
        ).fetchall():
            out[r["model_code"]][r["specimen"]] = r["label"]
        return out

    # ---- 改标 + 发成绩同事务 ----
    def relabel_and_issue(self, specimen, new_label, actor):
        if new_label not in LABELS:
            raise DomainError(422, "bad label")
        current = self.truths()
        if specimen not in current:
            raise DomainError(404, "unknown blind specimen")
        if not self.progress()["complete"]:
            raise DomainError(409, "cannot grade before submissions complete")
        self.label_guard()
        old = current[specimen]
        if old == new_label:
            raise DomainError(409, "relabel requires a different label")
        try:
            with self.conn:  # 同一事务：改标落定 + 快照签发一起提交/回滚
                self.conn.execute(
                    """INSERT INTO blind_label_change
                       (trial_id,specimen,old_label,new_label,changed_by)
                       VALUES (?,?,?,?,?)""",
                    (self.trial_id, specimen, old, new_label, actor),
                )
                return self._issue(actor)
        except Exception:
            raise

    def issue(self, actor):
        if not self.progress()["complete"]:
            raise DomainError(409, "cannot grade before submissions complete")
        self.label_guard()
        with self.conn:
            return self._issue(actor)

    def _issue(self, actor):
        pred_rows = self.conn.execute(
            "SELECT model_code,specimen,label,probabilities FROM blind_prediction "
            "WHERE trial_id=? ORDER BY model_code,specimen", (self.trial_id,)
        ).fetchall()
        truth_map = self.truths()
        label_snapshot = [{"specimen": s, "label": truth_map[s]} for s in sorted(truth_map)]
        prediction_snapshot = [dict(r) for r in pred_rows]
        predictions = {}
        for r in pred_rows:
            predictions.setdefault(r["model_code"], {})[r["specimen"]] = r["label"]
        version = self.conn.execute(
            "SELECT coalesce(max(label_version),0)+1 v FROM blind_grade_issue WHERE trial_id=?",
            (self.trial_id,),
        ).fetchone()["v"]
        from . import grading
        report = grading.build_report(predictions, truth_map)
        cur = self.conn.execute(
            """INSERT INTO blind_grade_issue
               (trial_id,issued_by,label_version,prediction_sha256,label_sha256,
                prediction_snapshot,label_snapshot,report)
               VALUES (?,?,?,?,?,?,?,?)""",
            (self.trial_id, actor, version, digest(prediction_snapshot), digest(label_snapshot),
             json.dumps(prediction_snapshot), json.dumps(label_snapshot), json.dumps(report)),
        )
        return {"issue_id": cur.lastrowid, "label_version": version,
                "prediction_sha256": digest(prediction_snapshot),
                "label_sha256": digest(label_snapshot), "report": report}

    def recompute(self, issue_id):
        row = self.conn.execute(
            "SELECT * FROM blind_grade_issue WHERE id=?", (issue_id,)
        ).fetchone()
        if row is None:
            raise DomainError(404, "unknown issue")
        pred_snap = json.loads(row["prediction_snapshot"])
        label_snap = json.loads(row["label_snapshot"])
        predictions = {}
        for item in pred_snap:
            predictions.setdefault(item["model_code"], {})[item["specimen"]] = item["label"]
        truths = {item["specimen"]: item["label"] for item in label_snap}
        from . import grading
        recomputed = grading.build_report(predictions, truths)
        return {
            "issue_id": issue_id,
            "prediction_sha_match": digest(pred_snap) == row["prediction_sha256"],
            "label_sha_match": digest(label_snap) == row["label_sha256"],
            "report_matches_issuance": digest(recomputed) == digest(json.loads(row["report"])),
            "report": recomputed,
        }
