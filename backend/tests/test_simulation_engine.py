"""
test_simulation_engine.py  --  Automated tests for Collision Avoidance Simulation Engine
========================================================================================
Tests cover:
  1. API endpoint compatibility (/api/simulation/scenarios and /api/simulation/run).
  2. Input validation (unknown scenario, missing IDs, unphysical parameters).
  3. Deterministic reproducibility of synthetic scenarios.
  4. Real trajectory calculation, position continuity, and velocity step mechanics.
  5. Independent post-maneuver closest approach recomputation.
  6. Maneuver clearance achievement evaluation (achieved vs failed clearance).
  7. Collateral screening coverage and reporting.
  8. Telemetry frame synchronization for 3D visualization.
  9. Scientific caveats and limitations documentation.
"""

import math
from pathlib import Path
import pytest

import sys
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app as fa
from simulation_engine import (
    SYNTHETIC_SCENARIOS, get_synthetic_record, run_collision_avoidance_simulation
)


@pytest.fixture(scope="module")
def client():
    fa.SATELLITES = fa._load_satellites()
    fa.app.config["TESTING"] = True
    with fa.app.test_client() as c:
        yield c


class TestSimulationScenariosEndpoint:
    """Tests for GET /api/simulation/scenarios."""

    def test_list_scenarios_success(self, client):
        resp = client.get("/api/simulation/scenarios")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "synthetic_scenarios" in data
        assert len(data["synthetic_scenarios"]) >= 3
        assert "disclaimer" in data

        # Check required fields in each synthetic scenario
        for scen in data["synthetic_scenarios"]:
            assert "id" in scen
            assert "title" in scen
            assert "label" in scen
            assert "[SYNTHETIC_DEMO]" in scen["label"]
            assert "primary_norad" in scen
            assert "secondary_norad" in scen
            assert "expected_tca_min" in scen


class TestSimulationValidationAndErrorHandling:
    """Verifies rigorous input validation on simulation endpoints."""

    def test_missing_parameters(self, client):
        resp = client.post("/api/simulation/run", json={})
        assert resp.status_code == 400
        data = resp.get_json()
        assert "error" in data

    def test_unknown_scenario_id(self, client):
        resp = client.post("/api/simulation/run", json={"scenario_id": "NON_EXISTENT_SCENARIO"})
        assert resp.status_code == 404
        data = resp.get_json()
        assert "unknown scenario_id" in data["error"].lower()

    def test_unknown_norad_ids(self, client):
        resp = client.post("/api/simulation/run", json={"norad_a": 999998, "norad_b": 999999})
        assert resp.status_code == 404
        data = resp.get_json()
        assert "not found" in data["error"].lower()

    def test_invalid_deltav_negative(self, client):
        resp = client.post("/api/simulation/run", json={
            "scenario_id": "SYNTHETIC_LEO_CROSSING",
            "delta_v_m_s": -2.0,
        })
        assert resp.status_code == 400
        assert "delta_v_m_s must be positive" in resp.get_json()["error"]

    def test_invalid_deltav_excessive(self, client):
        resp = client.post("/api/simulation/run", json={
            "scenario_id": "SYNTHETIC_LEO_CROSSING",
            "delta_v_m_s": 500.0,
        })
        assert resp.status_code == 400
        assert "100 m/s" in resp.get_json()["error"]


class TestSimulationExecutionAndPhysics:
    """Verifies that simulation executes real astrodynamic propagation and recomputation."""

    def test_synthetic_leo_simulation_prograde(self, client):
        resp = client.post("/api/simulation/run", json={
            "scenario_id": "SYNTHETIC_LEO_CROSSING",
            "delta_v_m_s": 0.8,
            "direction": "prograde",
            "target_clearance_km": 10.0,
            "horizon_minutes": 90.0,
            "time_step_seconds": 30.0,
        })
        assert resp.status_code == 200
        sim = resp.get_json()

        assert sim["status"] == "COMPLETED"
        assert sim["scenario_info"]["is_synthetic"] is True
        assert sim["scenario_info"]["scenario_id"] == "SYNTHETIC_LEO_CROSSING"

        # Check initial encounter metrics
        init = sim["initial_encounter"]
        assert "miss_distance_km" in init
        assert "tca_minutes" in init
        assert "relative_speed_km_s" in init
        assert init["miss_distance_km"] < 5.0, "Scenario should model a close approach"
        assert init["relative_speed_km_s"] > 5.0, "LEO crossing speed should be realistic (>5 km/s)"

        # Check post-maneuver encounter metrics
        post = sim["post_maneuver_encounter"]
        assert "miss_distance_km" in post
        assert "miss_distance_improvement_km" in post
        assert "target_clearance_achieved" in post
        assert "tca_shift_seconds" in post

        # Maneuver applied metrics
        man = sim["maneuver_applied"]
        assert man["delta_v_m_s"] == 0.8
        assert man["dv_mag"] == 0.8
        assert man["direction"] == "prograde_along_track"
        assert "semi_major_axis_change_m" in man
        # Prograde burn must increase semi-major axis (da > 0)
        assert man["semi_major_axis_change_m"] > 0, "Prograde along-track burn must increase semi-major axis"

        # Collateral screening
        collat = sim["collateral_screening"]
        assert collat["screening_completed"] is True
        assert collat["catalog_objects_screened"] > 0
        assert collat["screening_threshold_km"] == 10.0

        # Telemetry frames verification
        frames = sim["telemetry_frames"]
        assert len(frames) >= 50
        first_frame = frames[0]
        assert "prim_base" in first_frame
        assert "prim_man" in first_frame
        assert "sec" in first_frame
        assert "sep_base_km" in first_frame
        assert "sep_man_km" in first_frame

        # Position continuity before maneuver burn:
        # Before burn epoch, prim_base and prim_man must be identical!
        burn_epoch_m = man["burn_epoch_minutes"]
        for f in frames:
            if f["t_min"] < burn_epoch_m - 0.5:
                # Within sub-millimeter precision
                dx = abs(f["prim_base"][0] - f["prim_man"][0])
                dy = abs(f["prim_base"][1] - f["prim_man"][1])
                dz = abs(f["prim_base"][2] - f["prim_man"][2])
                assert dx < 0.005 and dy < 0.005 and dz < 0.005, f"Position discontinuity before burn at t={f['t_min']}"

    def test_retrograde_maneuver_decreases_semi_major_axis(self, client):
        resp = client.post("/api/simulation/run", json={
            "scenario_id": "SYNTHETIC_LEO_CROSSING",
            "delta_v_m_s": 0.5,
            "direction": "retrograde",
            "target_clearance_km": 15.0,
        })
        assert resp.status_code == 200
        sim = resp.get_json()
        man = sim["maneuver_applied"]
        assert man["direction"] == "retrograde_along_track"
        # Retrograde burn must decrease semi-major axis (da < 0)
        assert man["semi_major_axis_change_m"] < 0, "Retrograde along-track burn must decrease semi-major axis"

    def test_target_clearance_evaluation_distinction(self, client):
        """Tests that clearance achieved flag distinguishes between meeting and failing target."""
        # Case A: Very high clearance requirement (100 km) with tiny 0.02 m/s burn -> fails
        resp_fail = client.post("/api/simulation/run", json={
            "scenario_id": "SYNTHETIC_LEO_CROSSING",
            "delta_v_m_s": 0.02,
            "direction": "prograde",
            "target_clearance_km": 100.0,
        })
        assert resp_fail.status_code == 200
        data_fail = resp_fail.get_json()
        assert data_fail["post_maneuver_encounter"]["target_clearance_achieved"] is False
        assert data_fail["post_maneuver_encounter"]["clearance_margin_km"] < 0

        # Case B: Modest clearance requirement (2 km) with strong 2.5 m/s burn -> passes
        resp_pass = client.post("/api/simulation/run", json={
            "scenario_id": "SYNTHETIC_LEO_CROSSING",
            "delta_v_m_s": 2.5,
            "direction": "prograde",
            "target_clearance_km": 2.0,
        })
        assert resp_pass.status_code == 200
        data_pass = resp_pass.get_json()
        assert data_pass["post_maneuver_encounter"]["target_clearance_achieved"] is True
        assert data_pass["post_maneuver_encounter"]["clearance_margin_km"] >= 0

    def test_deterministic_reproducibility(self, client):
        """Verifies that running the same synthetic scenario twice produces identical numerical results."""
        payload = {
            "scenario_id": "SYNTHETIC_NEAR_MISS_POLAR",
            "delta_v_m_s": 1.0,
            "direction": "cross_track_north",
            "target_clearance_km": 12.0,
            "horizon_minutes": 60.0,
            "time_step_seconds": 60.0,
        }
        resp1 = client.post("/api/simulation/run", json=payload).get_json()
        resp2 = client.post("/api/simulation/run", json=payload).get_json()

        assert resp1["initial_encounter"]["miss_distance_km"] == resp2["initial_encounter"]["miss_distance_km"]
        assert resp1["post_maneuver_encounter"]["miss_distance_km"] == resp2["post_maneuver_encounter"]["miss_distance_km"]
        assert resp1["maneuver_applied"]["semi_major_axis_change_m"] == resp2["maneuver_applied"]["semi_major_axis_change_m"]

    def test_catalog_pair_simulation(self, client):
        """Verifies simulation execution on real catalog satellite pairs."""
        sats = list(fa.SATELLITES.keys())
        norad_a = sats[0]
        norad_b = sats[1]

        resp = client.post("/api/simulation/run", json={
            "norad_a": norad_a,
            "norad_b": norad_b,
            "delta_v_m_s": 0.5,
            "direction": "prograde",
            "horizon_minutes": 60.0,
            "time_step_seconds": 45.0,
        })
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["status"] == "COMPLETED"
        assert data["scenario_info"]["is_synthetic"] is False
        assert data["participants"]["primary"]["norad_id"] == norad_a
        assert data["participants"]["secondary"]["norad_id"] == norad_b
        assert "disclaimer" in data
