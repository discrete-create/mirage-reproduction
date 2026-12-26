"""Report the Qwen3.5-9B run's current experimental stage."""

from datetime import datetime, timezone
from onevision_protocol import MODEL, ROOT, atomic

STATUS = ROOT / "QUEUE_STATUS.json"


def write_status(state, current=None, **values):
    return atomic(STATUS, {"state": state, "current_stage": current, "model": str(MODEL),
                           "updated_utc": datetime.now(timezone.utc).isoformat(), **values})
