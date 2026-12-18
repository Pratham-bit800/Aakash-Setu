"""
test_contract_fixes.py - Regression tests for Phase 2 API and frontend contract fixes
=====================================================================================
Verifies:
  1. Maneuver parameter names: target_clearance_km vs miss_threshold_km, delta_v_m_s vs dv_mag.
  2. Conjunction response fields: norad_id_1/sat1_id, norad_id_2/sat2_id, miss_distance_km/min_distance_km, tca_utc/tca_iso, time_to_tca_hours.
  3. ML feature payload nesting and field name aliases (never replacing valid data with medians).
  4. Missing DOM element resolution in index.html.
"""

import json
from pathlib import Path
import pytest

import sys
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app as fa


@pytest.fixture(scope="module")
def client():
    fa.SATELLITES = fa._load_satellites()
    fa.app.config["TESTING"] = True
    with fa.app.test_client() as c:
        yield c


class TestManeuverParameterAliases:
    """Verifies that avoidance endpoints accept both canonical and legacy alias parameter names."""

    def test_avoidance_plan_canonical_and_alias_params(self, client):
        sats = list(fa.SATELLITES.keys())
        norad_a = sats[0]
        norad_b = sats[1]

        # 1. Test canonical names
        resp1 = client.get(
            f"/api/avoidance/plan?norad_a={norad_a}&norad_b={norad_b}&delta_v_m_s=1.2&target_clearance_km=25.0"
        )
        assert resp1.status_code == 200
        d1 = resp1.get_json()
        assert d1["target_clearance_km"] == 25.0
        assert d1["miss_threshold_km"] == 25.0
        assert d1["delta_v_m_s"] == 1.2
        assert d1["dv_mag"] == 1.2

        # 2. Test legacy alias names: dv_mag and miss_threshold_km
        resp2 = client.get(
            f"/api/avoidance/plan?norad_a={norad_a}&norad_b={norad_b}&dv_mag=1.8&miss_threshold_km=30.0"
        )
        assert resp2.status_code == 200
        d2 = resp2.get_json()
        assert d2["target_clearance_km"] == 30.0
        assert d2["miss_threshold_km"] == 30.0
        assert d2["delta_v_m_s"] == 1.8
        assert d2["dv_mag"] == 1.8

        # Verify candidate fields contain both canonical and alias names
        for cand in d2.get("candidates", []):
            assert "delta_v_m_s" in cand
            assert "dv_mag" in cand
            assert "after_miss_distance_km" in cand
            assert "post_burn_miss_km" in cand
            assert "miss_distance_improvement_km" in cand
            assert "delta_miss_km" in cand

    def test_avoidance_evaluate_aliases(self, client):
        sats = list(fa.SATELLITES.keys())
        norad_a = sats[0]
        norad_b = sats[1]

        resp = client.get(
            f"/api/avoidance/evaluate?norad_a={norad_a}&norad_b={norad_b}&direction=prograde&dv_mag=0.8&miss_threshold_km=18.0"
        )
        assert resp.status_code == 200
        data = resp.get_json()
        if data.get("status") != "SAFE":
            assert data["delta_v_m_s"] == 0.8
            assert data["dv_mag"] == 0.8
            assert data["target_clearance_km"] == 18.0
            assert data["miss_threshold_km"] == 18.0

    def test_avoidance_trajectory_aliases(self, client):
        resp = client.get("/api/avoidance/trajectory?norad_id=25544&direction=prograde&dv_mag=0.75&steps=40")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["delta_v_m_s"] == 0.75
        assert data["dv_mag"] == 0.75
        assert len(data["orbit_path"]) == 40


class TestConjunctionResponseFields:
    """Verifies that screening alert payloads contain both canonical and frontend fields."""

    def test_screen_alert_fields(self, client):
        resp = client.get("/api/screen?threshold_km=200.0&horizon_minutes=120.0&limit=30")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "alerts" in data

        if data["alerts"]:
            alert = data["alerts"][0]
            # Primary satellite ID
            assert "norad_id_1" in alert
            assert "sat1_id" in alert
            assert alert["norad_id_1"] == alert["sat1_id"]

            # Secondary satellite ID
            assert "norad_id_2" in alert
            assert "sat2_id" in alert
            assert alert["norad_id_2"] == alert["sat2_id"]

            # Miss distance
            assert "miss_distance_km" in alert
            assert "min_distance_km" in alert
            assert alert["miss_distance_km"] == alert["min_distance_km"]

            # TCA timestamp
            assert "tca_utc" in alert
            assert "tca_iso" in alert
            assert alert["tca_utc"] == alert["tca_iso"]

            # Time to TCA
            assert "tca_minutes_from_start" in alert
            assert "time_to_tca_hours" in alert
            assert isinstance(alert["time_to_tca_hours"], (int, float))


class TestMLPayloadNestingAndAliases:
    """Verifies that ML risk prediction correctly parses nested payloads and aliases."""

    def test_ml_flat_payload(self, client):
        resp = client.post("/api/v1/ml/predict_risk", json={
            "time_to_tca": 1.2,
            "miss_distance": 320.0,
            "relative_speed": 14200.0,
            "c_object_type": "DEBRIS",
            "mahalanobis_distance": 1.8,
        })
        assert resp.status_code == 200
        data = resp.get_json()
        assert "predicted_log10_risk" in data
        assert "is_high_risk" in data

    def test_ml_nested_features_payload_with_aliases(self, client):
        # Frontend format: nested under 'features' with legacy aliases
        resp = client.post("/api/v1/ml/predict_risk", json={
            "features": {
                "time_to_tca_hours": 1.2,
                "miss_distance_m": 320.0,
                "relative_speed_m_s": 14200.0,
                "secondary_object_type": "DEBRIS",
                "mahalanobis_distance": 1.8,
            }
        })
        assert resp.status_code == 200
        data = resp.get_json()
        assert "predicted_log10_risk" in data
        assert "predicted_risk_log10" in data
        assert "prediction" in data

    def test_ml_does_not_silently_revert_to_medians(self, client):
        """Verifies that changing encounter features actually changes the prediction."""
        # Encounter 1: Close encounter (50 m miss distance, high risk)
        resp1 = client.post("/api/v1/ml/predict_risk", json={
            "features": {
                "time_to_tca_hours": 0.5,
                "miss_distance_m": 50.0,
                "relative_speed_m_s": 14500.0,
                "secondary_object_type": "DEBRIS",
                "mahalanobis_distance": 0.5,
            }
        })
        assert resp1.status_code == 200
        risk1 = resp1.get_json()["predicted_log10_risk"]

        # Encounter 2: Distant encounter (45000 m miss distance, low risk)
        resp2 = client.post("/api/v1/ml/predict_risk", json={
            "features": {
                "time_to_tca_hours": 5.0,
                "miss_distance_m": 45000.0,
                "relative_speed_m_s": 8000.0,
                "secondary_object_type": "PAYLOAD",
                "mahalanobis_distance": 12.0,
            }
        })
        assert resp2.status_code == 200
        risk2 = resp2.get_json()["predicted_log10_risk"]

        # If data were replaced by default medians, risk1 and risk2 would be identical
        assert risk1 != risk2, "Prediction should differ when inputs differ, proving inputs are not overwritten with medians"
        assert risk1 > risk2, f"Close encounter ({risk1}) should have higher risk than distant encounter ({risk2})"


class TestDOMIntegrity:
    """Verifies that DOM IDs used by Javascript controls exist in index.html."""

    def test_required_dom_ids_exist(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)

        required_ids = [
            "grid-refine-result",
            "btn-grid-refine",
            "btn-run-screen",
            "screening-status",
            "conjunctions-list",
            "btn-plan-avoidance",
            "avoidance-candidates-list",
            "btn-predict-ml",
            "ml-result-display",
            "ml-time-tca",
            "ml-miss-dist",
            "ml-rel-speed",
            "ml-obj-type",
            "ml-mahalanobis",
            # Simulation Feature DOM Elements
            "tab-simulation",
            "view-simulation",
            "sim-scenario-select",
            "sim-custom-norads",
            "sim-norad-a",
            "sim-norad-b",
            "sim-dv",
            "sim-direction",
            "sim-clearance",
            "sim-horizon",
            "sim-step",
            "btn-run-simulation",
            "sim-results-card",
            "sim-playback-bar",
            "sim-play-pause-btn",
            "sim-reset-btn",
            "sim-scrubber",
            "sim-time-label",
            "sim-burn-indicator",
            "sim-strip-sep-base",
            "sim-strip-sep-man",
            "sim-strip-goal",
            "sim-strip-tca",
        ]
        for rid in required_ids:
            assert f'id="{rid}"' in html, f"Missing required DOM element id={rid}"
