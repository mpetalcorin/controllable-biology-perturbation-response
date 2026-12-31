"""Verify the bundled artificial inference artifact through the HTTP schema."""
import argparse
import json
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient
from .service import app

def verify():
    client = TestClient(app)
    scenarios = json.loads(Path("results/scenarios.json").read_text())
    health = client.get("/health")
    assert health.status_code == 200
    valid = []
    for regime in ("nominal", "new_pairs", "new_targets"):
        scenario = next(s for s in scenarios if s["regime"] == regime)
        request = {"baseline": scenario["baseline"], "context": scenario["context"],
                   "changes": [{"node": int(i), "sign": int(scenario["intervention"][i])}
                               for i in scenario["selected_nodes"]]}
        response = client.post("/v1/predict", json=request)
        assert response.status_code == 200, response.text
        prediction = response.json()
        expected_status = "synthetic_prediction" if regime == "nominal" else "review_required_unseen_pattern"
        assert prediction["status"] == expected_status
        error = float(np.max(np.abs(np.asarray(prediction["prediction"]) - scenario["prediction"])))
        assert error < 1e-5, error
        valid.append({"regime": regime, "http_status": response.status_code,
                      "inference_status": prediction["status"],
                      "max_abs_difference_from_stored_prediction": error})
    request["changes"][0]["sign"] = 0
    invalid = client.post("/v1/predict", json=request)
    assert invalid.status_code == 422
    return {"health": health.status_code, "valid_requests": valid,
            "invalid_request_status": invalid.status_code, "scope": "local synthetic API smoke test"}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.dumps(verify(), indent=2) + "\n"
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
