"""Follow up on due cases every few minutes: python -m app.worker"""

from __future__ import annotations

import logging
import os
import time

from app.db.database import get_session_factory
from app.services.recovery_service import run_due_cases


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    interval = max(10, int(os.getenv("RECOVERAI_WORKER_SECONDS", "300")))
    while True:
        try:
            done = run_due_cases(get_session_factory())
            logging.info("Moved %s case(s)", len(done))
        except Exception:
            logging.exception("Could not check for due cases")
        time.sleep(interval)


if __name__ == "__main__":
    main()
