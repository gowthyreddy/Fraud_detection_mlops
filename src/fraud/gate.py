"""Champion/challenger promotion gate.

A retrained model is deployed only if it (a) clears an absolute floor and
(b) does not regress against the model currently serving traffic. Both models
are scored on the same fixed hold-out month, so the comparison is apples to
apples.

CI runners start with an empty MLflow store, so the champion's score lives in
champion.json (committed). The workflow commits the updated file back only
after the deploy succeeds, so it always reflects what is actually serving.

Run: python -m fraud.gate   (exit 1 blocks the deploy)
"""

import json
import os
import sys
from datetime import date
from pathlib import Path

from fraud.train import CHALLENGER_PATH

CHAMPION_PATH = Path(__file__).resolve().parents[2] / "champion.json"
MIN_AUC = 0.85  # absolute floor: never ship a model worse than this
ALLOWED_REGRESSION = 0.001  # tolerance for run-to-run training noise


def decide(challenger_auc: float, champion_auc: float | None) -> tuple[bool, str]:
    if challenger_auc < MIN_AUC:
        return False, f"below floor: {challenger_auc:.4f} < {MIN_AUC}"
    if champion_auc is None:
        return True, f"no champion on record, promoting {challenger_auc:.4f}"
    if challenger_auc < champion_auc - ALLOWED_REGRESSION:
        return False, f"regression: {challenger_auc:.4f} < champion {champion_auc:.4f}"
    return True, f"promoted: {challenger_auc:.4f} vs champion {champion_auc:.4f}"


def main() -> None:
    challenger = json.loads(CHALLENGER_PATH.read_text())
    champion = json.loads(CHAMPION_PATH.read_text()) if CHAMPION_PATH.exists() else {}

    ok, reason = decide(challenger["auc_eval_month3"], champion.get("auc_eval_month3"))
    print(f"gate {'PASS' if ok else 'FAIL'} - {reason}")
    if not ok:
        sys.exit(1)

    run = os.environ.get("GITHUB_RUN_NUMBER")
    CHAMPION_PATH.write_text(
        json.dumps(
            {
                "auc_eval_month3": round(challenger["auc_eval_month3"], 4),
                "image_tag": f"run-{run}" if run else "local",
                "promoted_at": date.today().isoformat(),
                "previous_auc": champion.get("auc_eval_month3"),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
