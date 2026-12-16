# the competition's own reference policy: every setpoint mid-range, every device on
import sys
for _p in ("D:/ml-work/sbsim/data/kaggle_evaluation", "D:/ml-work/sbsim/data"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from kaggle_evaluation.smart_buildings_inference_server import DefaultPolicy as SubmissionPolicy
