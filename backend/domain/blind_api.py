"""赛前盲测对比接口。

角色：
- operator/admin 跑预测（可反复调用，断点续跑、重试不覆盖）；
- 标签在两套模型交齐前密封，任何接口都不返回盲标签；
- 仅 admin（班长）可揭标签、改标签并发成绩；
- viewer 及以上可看进度、已签发成绩与复算结果。
"""
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from core.access import allow
from core.db import transaction

from . import blind_trial

router = APIRouter(prefix="/blind", tags=["Pre-match blind model comparison"])


class CreateTrial(BaseModel):
    name: str = Field(min_length=3, max_length=60)
    holdout_groups: list[int] = Field(min_length=1)


class Relabel(BaseModel):
    specimen: str = Field(min_length=3, max_length=80)
    new_label: str = Field(pattern="^(normal|contact_drift|mapping_shift)$")


@router.post("/trials")
def create_trial(spec: CreateTrial, actor=Depends(allow("admin"))):
    with transaction() as conn:
        return blind_trial.create_trial(conn, spec.name, spec.holdout_groups)


@router.get("/trials/{trial_id}/progress")
def progress(trial_id: int, actor=Depends(allow("admin", "operator", "viewer"))):
    with transaction() as conn:
        trial = blind_trial.get_trial(conn, trial_id)
        return {"trial_id": trial_id, "status": trial["status"],
                "holdout_groups": trial["holdout_groups"],
                **blind_trial.prediction_progress(conn, trial_id)}


@router.post("/trials/{trial_id}/run")
def run(trial_id: int, actor=Depends(allow("admin", "operator"))):
    """跑预测（或续跑）。已交预测一律保留，不覆盖。"""
    with transaction() as conn:
        return blind_trial.run_predictions(conn, trial_id)


@router.post("/trials/{trial_id}/reveal")
def reveal(trial_id: int, actor=Depends(allow("admin"))):
    with transaction() as conn:
        return blind_trial.reveal(conn, trial_id)


@router.get("/trials/{trial_id}/labels")
def labels(trial_id: int, actor=Depends(allow("admin", "operator", "viewer"))):
    """揭盲后才返回盲标签；密封期 403。"""
    with transaction() as conn:
        trial = blind_trial.get_trial(conn, trial_id)
        blind_trial.label_guard(conn, trial)
        return {"trial_id": trial_id, "labels": blind_trial.truths(conn, trial_id)}


@router.get("/trials/{trial_id}/predictions")
def predictions(trial_id: int, actor=Depends(allow("admin", "operator", "viewer"))):
    with transaction() as conn:
        return {"trial_id": trial_id, "predictions": blind_trial.current_predictions(conn, trial_id)}


@router.post("/trials/{trial_id}/issue")
def issue(trial_id: int, actor=Depends(allow("admin"))):
    with transaction() as conn:
        return blind_trial.issue_grades(conn, trial_id, actor["username"])


@router.post("/trials/{trial_id}/relabel-and-issue")
def relabel_and_issue(trial_id: int, spec: Relabel, actor=Depends(allow("admin"))):
    """改标与发成绩同一事务：改标先落定，再用原预测按新标签重算。"""
    with transaction() as conn:
        return blind_trial.correct_label_and_issue(
            conn, trial_id, spec.specimen, spec.new_label, actor["username"]
        )


@router.get("/issues/{issue_id}")
def issue_detail(issue_id: int, actor=Depends(allow("admin", "operator", "viewer"))):
    with transaction() as conn:
        issue = blind_trial.get_issue(conn, issue_id)
        return {"id": issue["id"], "trial_id": issue["trial_id"],
                "issued_by": issue["issued_by"], "label_version": issue["label_version"],
                "prediction_sha256": issue["prediction_sha256"],
                "label_sha256": issue["label_sha256"],
                "issued_at": issue["issued_at"], "report": issue["report"]}


@router.post("/issues/{issue_id}/recompute")
def recompute(issue_id: int, actor=Depends(allow("admin", "operator", "viewer"))):
    """按签发当时冻结的预测与标签快照复算，不依赖当前表状态。"""
    with transaction() as conn:
        return blind_trial.recompute(conn, issue_id)
