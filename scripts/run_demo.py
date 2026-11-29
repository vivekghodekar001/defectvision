import json, sys
sys.path.insert(0, "src")
from defectvision.core import evaluate
print(json.dumps({"synthetic_defect_classification": evaluate()}, indent=2))
