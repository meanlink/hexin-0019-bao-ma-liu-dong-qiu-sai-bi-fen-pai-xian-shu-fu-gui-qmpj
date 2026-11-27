from core.errors import DomainError

from . import blind_trial
from .diagnosis import calculate


def run(conn, kind, payload):
    if kind == "classify_lamp_pattern":
        return calculate(conn, payload["sweep_id"], payload["sample_revision"])
    if kind == "blind_predictions":
        return blind_trial.run_predictions(conn, payload["trial_id"])
    raise DomainError(422, "unsupported lamp diagnostic task")
