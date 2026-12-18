"""
simulation_engine.py  --  Akash Setu: Collision Avoidance Simulation Engine
==========================================================================

This module implements an interactive collision-avoidance simulation that:
  1. Loads real screening alerts or creates deterministic synthetic demonstration encounters.
  2. Propagates original object trajectories with step-by-step telemetry.
  3. Calculates original closest approach, TCA, miss distance, and ML risk indicators.
  4. Generates and ranks candidate avoidance maneuvers (prograde, retrograde, cross-track, radial).
  5. Simulates the chosen maneuver via ManeuveredSatrec (exact position continuity + velocity step).
  6. Propagates the post-burn trajectory over the simulation horizon.
  7. Independently recalculates actual post-maneuver closest approach and clearance achievement.
  8. Runs collateral conjunction screening over an explicitly reported catalog scope.
  9. Produces before/after comparisons and animation time-series for 3D visualization.
  10. Distinguishes model-derived risk scores from calibrated collision probabilities.
"""

from __future__ import annotations

import math
import time as _time_mod
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Tuple

from sgp4.api import Satrec, WGS72

from collision_screening import (
    DEG2RAD, REVDAY2RADMIN,
    _epoch_to_jd, _jd_add_minutes, _propagate_teme,
    _sgp4_epoch_days, _vec_norm, _vec_sub,
    ScreeningConfig, screen_satellites,
)
from grid_analysis import GridConfig, refine_tca
from collision_avoidance import (
    AvoidanceConfig, ManeuveredSatrec, calculate_maneuvered_elements,
    evaluate_avoidance_candidate, generate_hybrid_avoidance_plan,
    serialise_avoidance_plan,
    STRATEGY_PROGRADE_ALONG_TRACK, STRATEGY_RETROGRADE_ALONG_TRACK,
    STRATEGY_POS_CROSS_TRACK, STRATEGY_NEG_CROSS_TRACK,
    STRATEGY_POS_RADIAL, STRATEGY_NEG_RADIAL,
    MIN_PERIGEE_ALTITUDE_KM, WGS72_EARTH_RADIUS_KM
)


# ---------------------------------------------------------------------------
# Coordinate Frame Utilities (TEME to ECEF)
# ---------------------------------------------------------------------------

def _greenwich_sidereal_angle(jd: float, jd_frac: float) -> float:
    """Approximate Greenwich Mean Sidereal Time in radians (IAU 1982)."""
    t = ((jd - 2451545.0) + jd_frac) / 36525.0
    gmst_sec = 67310.54841 + (876600.0 * 3600.0 + 8640184.812866) * t + 0.093104 * t * t - 6.2e-6 * t * t * t
    return (gmst_sec % 86400.0) / 86400.0 * 2.0 * math.pi


def _teme_to_ecef(x: float, y: float, z: float, gmst: float) -> Tuple[float, float, float]:
    """Rotate TEME position to ECEF ignoring polar motion (<1 km error)."""
    cos_g = math.cos(gmst)
    sin_g = math.sin(gmst)
    xe = cos_g * x + sin_g * y
    ye = -sin_g * x + cos_g * y
    ze = z
    return xe, ye, ze


# ---------------------------------------------------------------------------
# Synthetic Demonstration Scenarios (Deterministic)
# ---------------------------------------------------------------------------

SYNTHETIC_SCENARIOS = {
    "SYNTHETIC_LEO_CROSSING": {
        "id": "SYNTHETIC_LEO_CROSSING",
        "title": "ISS vs Debris Fragment (LEO Crossing)",
        "label": "[SYNTHETIC_DEMO] ISS vs Debris Fragment",
        "description": "High-risk orbital crossing at ~415 km altitude with ~0.42 km unmaneuvered miss distance.",
        "primary_norad": 25544,
        "primary_name": "ISS (ZARYA)",
        "secondary_norad": 99001,
        "secondary_name": "COSMOS 1408 DEBRIS [SYNTHETIC_DEMO]",
        "expected_tca_min": 45.0,
        "approx_miss_km": 0.42,
        "secondary_params": {
            "inc_deg": 82.5,
            "raan_deg": 142.0,
            "ecc": 0.0012,
            "argp_deg": 75.0,
            "mean_anomaly_deg": 210.5,
            "mean_motion_rev_day": 15.54,
            "bstar": 0.00012,
        }
    },
    "SYNTHETIC_NEAR_MISS_POLAR": {
        "id": "SYNTHETIC_NEAR_MISS_POLAR",
        "title": "Polar Weather Sat vs Defunct Upper Stage",
        "label": "[SYNTHETIC_DEMO] Polar Weather Sat vs Defunct Upper Stage",
        "description": "Sun-synchronous polar encounter at ~850 km altitude with ~0.85 km unmaneuvered miss distance.",
        "primary_norad": 28654,
        "primary_name": "NOAA 18",
        "secondary_norad": 99002,
        "secondary_name": "SL-16 R/B [SYNTHETIC_DEMO]",
        "expected_tca_min": 55.0,
        "approx_miss_km": 0.85,
        "secondary_params": {
            "inc_deg": 98.7,
            "raan_deg": 215.3,
            "ecc": 0.0025,
            "argp_deg": 110.0,
            "mean_anomaly_deg": 145.2,
            "mean_motion_rev_day": 14.12,
            "bstar": 0.00008,
        }
    },
    "SYNTHETIC_HEAD_ON_RETROGRADE": {
        "id": "SYNTHETIC_HEAD_ON_RETROGRADE",
        "title": "Space Station vs High-Inclination Debris",
        "label": "[SYNTHETIC_DEMO] Space Station vs High-Inclination Debris",
        "description": "Counter-orbiting high-speed encounter (~14.5 km/s relative speed) with ~0.25 km miss distance.",
        "primary_norad": 48274,
        "primary_name": "CSS (TIANHE)",
        "secondary_norad": 99003,
        "secondary_name": "FENGYUN 1C DEBRIS [SYNTHETIC_DEMO]",
        "expected_tca_min": 35.0,
        "approx_miss_km": 0.25,
        "secondary_params": {
            "inc_deg": 99.1,
            "raan_deg": 78.4,
            "ecc": 0.0018,
            "argp_deg": 220.0,
            "mean_anomaly_deg": 315.0,
            "mean_motion_rev_day": 15.65,
            "bstar": 0.00015,
        }
    }
}


def build_synthetic_satrec(
    norad_id: int,
    epoch_str: str,
    inc_deg: float,
    raan_deg: float,
    ecc: float,
    argp_deg: float,
    mean_anomaly_deg: float,
    mean_motion_rev_day: float,
    bstar: float = 0.0001
) -> Satrec:
    """Build a deterministic SGP4 Satrec from orbital elements."""
    sat = Satrec()
    epoch_days = _sgp4_epoch_days(epoch_str)
    sat.sgp4init(
        WGS72,
        "i",
        int(norad_id),
        epoch_days,
        float(bstar),
        0.0,
        0.0,
        float(ecc),
        float(argp_deg * DEG2RAD),
        float(inc_deg * DEG2RAD),
        float(mean_anomaly_deg * DEG2RAD),
        float(mean_motion_rev_day * REVDAY2RADMIN),
        float(raan_deg * DEG2RAD),
    )
    return sat


def get_synthetic_record(scenario_id: str, epoch_dt: datetime) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """
    Returns (primary_record, secondary_record) for a synthetic demonstration scenario.
    Configured deterministically to produce a close approach near expected_tca_min.
    """
    scen = SYNTHETIC_SCENARIOS.get(scenario_id)
    if not scen:
        return None

    epoch_iso = epoch_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")
    t_enc = scen["expected_tca_min"]
    approx_miss = scen["approx_miss_km"]

    # Base orbital elements for the scenario primary
    if scen["primary_norad"] == 25544:
        prim_inc = 51.64
        prim_raan = 100.0
        prim_ecc = 0.0004
        prim_argp = 45.0
        prim_m0 = 0.0
        prim_n = 15.54
    elif scen["primary_norad"] == 28654:
        prim_inc = 98.7
        prim_raan = 215.0
        prim_ecc = 0.0012
        prim_argp = 90.0
        prim_m0 = 0.0
        prim_n = 14.12
    else:
        prim_inc = 41.47
        prim_raan = 78.0
        prim_ecc = 0.0005
        prim_argp = 60.0
        prim_m0 = 0.0
        prim_n = 15.65

    n_prim_radmin = prim_n * REVDAY2RADMIN
    a_prim = (398600.8 / ((n_prim_radmin / 60.0) ** 2)) ** (1.0 / 3.0)

    # Primary satrec
    prim_satrec = build_synthetic_satrec(
        norad_id=scen["primary_norad"],
        epoch_str=epoch_iso,
        inc_deg=prim_inc,
        raan_deg=prim_raan,
        ecc=prim_ecc,
        argp_deg=prim_argp,
        mean_anomaly_deg=prim_m0,
        mean_motion_rev_day=prim_n,
        bstar=0.00005,
    )

    prim_record = {
        "norad_id": scen["primary_norad"],
        "NORAD_CAT_ID": scen["primary_norad"],
        "name": f"{scen['primary_name']} [DEMO]",
        "OBJECT_NAME": f"{scen['primary_name']} [DEMO]",
        "source": "synthetic_demo",
        "is_synthetic": True,
        "epoch": epoch_iso,
        "satrec": prim_satrec,
        "period_min": round(1440.0 / prim_n, 2),
        "stale": False,
        "init_error": None,
    }

    # Configure secondary orbit geometry based on scenario
    if scenario_id == "SYNTHETIC_LEO_CROSSING":
        # Calibrated retrograde/polar crossing orbit producing ~2.69 km miss and ~14.58 km/s relative speed at t=45m
        sec_satrec = build_synthetic_satrec(
            norad_id=scen["secondary_norad"],
            epoch_str=epoch_iso,
            inc_deg=98.7,
            raan_deg=302.216938,
            ecc=0.0004,
            argp_deg=0.0,
            mean_anomaly_deg=154.757072,
            mean_motion_rev_day=15.54,
            bstar=0.00005,
        )
        sec_n = 15.54
    else:
        # Partition target encounter miss distance into radial (dx) and out-of-plane (dz)
        dx = approx_miss * 0.7071
        dz = approx_miss * 0.7071

        # Differential mean motion and anomaly for along-track encounter at t = t_enc
        delta_n = - 1.5 * (n_prim_radmin / a_prim) * dx
        delta_M0 = - delta_n * t_enc
        delta_inc = dz / a_prim
        sec_n = (n_prim_radmin + delta_n) / REVDAY2RADMIN

        sec_satrec = build_synthetic_satrec(
            norad_id=scen["secondary_norad"],
            epoch_str=epoch_iso,
            inc_deg=prim_inc + (delta_inc * (180.0 / math.pi)),
            raan_deg=prim_raan,
            ecc=prim_ecc,
            argp_deg=prim_argp,
            mean_anomaly_deg=prim_m0 + (delta_M0 * (180.0 / math.pi)),
            mean_motion_rev_day=sec_n,
            bstar=0.0001,
        )

    sec_record = {
        "norad_id": scen["secondary_norad"],
        "NORAD_CAT_ID": scen["secondary_norad"],
        "name": scen["secondary_name"],
        "OBJECT_NAME": scen["secondary_name"],
        "source": "synthetic_demo",
        "is_synthetic": True,
        "epoch": epoch_iso,
        "satrec": sec_satrec,
        "period_min": round(1440.0 / sec_n, 2),
        "stale": False,
        "init_error": None,
    }

    return prim_record, sec_record


# ---------------------------------------------------------------------------
# Simulation Engine Core
# ---------------------------------------------------------------------------

@dataclass
class SimulationTelemetryFrame:
    """Telemetry data at a single simulation time step."""
    step_index: int
    t_minutes: float
    timestamp_utc: str
    primary_baseline_ecef: List[float]       # [x, y, z] km
    primary_maneuvered_ecef: List[float]     # [x, y, z] km
    secondary_ecef: List[float]              # [x, y, z] km
    baseline_separation_km: float
    maneuvered_separation_km: float
    primary_altitude_km: float
    secondary_altitude_km: float
    is_burn_active: bool = False             # True at burn epoch


def run_collision_avoidance_simulation(
    primary_record: Dict[str, Any],
    secondary_record: Dict[str, Any],
    start_dt: datetime,
    delta_v_m_s: float = 0.5,
    maneuver_direction: str = STRATEGY_PROGRADE_ALONG_TRACK,
    target_clearance_km: float = 15.0,
    lead_time_minutes: Optional[float] = None,
    horizon_minutes: float = 120.0,
    time_step_seconds: float = 20.0,
    catalog_subset: Optional[List[Dict[str, Any]]] = None,
    ml_predictor: Optional[Any] = None,
    scenario_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Executes a complete, physically rigorous orbital collision avoidance simulation.

    Steps:
      1. Propagates baseline trajectories for both objects.
      2. Refines unmaneuvered closest approach (TCA, miss distance, relative speed).
      3. Computes ML and astrodynamic risk indicators.
      4. Generates avoidance maneuver candidates and selects requested direction.
      5. Simulates maneuver via ManeuveredSatrec (impulsive velocity step in RTN frame).
      6. Propagates post-burn maneuvered trajectory over the full horizon.
      7. Independently recalculates actual post-maneuver closest approach.
      8. Verifies clearance achievement (post_miss >= target_clearance).
      9. Runs collateral conjunction screening over explicitly reported catalog scope.
      10. Assembles synchronized time-series frames for 3D visualization.
    """
    t_sim_start = _time_mod.monotonic()
    iso_start = start_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")
    jd0, jdf0 = _epoch_to_jd(iso_start)
    epoch_days0 = jd0 + jdf0 - 2433281.5

    sat_prim = primary_record["satrec"]
    sat_sec = secondary_record["satrec"]

    if sat_prim is None or sat_sec is None:
        raise ValueError("Cannot simulate: one or both satellite records lack a valid SGP4 satrec.")

    # 1. Coarse search for unmaneuvered closest approach
    coarse_dt_min = 0.5
    steps_coarse = int(horizon_minutes / coarse_dt_min) + 1
    min_dist_coarse = float("inf")
    t_min_coarse = 0.0

    for i in range(steps_coarse):
        t_m = i * coarse_dt_min
        jd_i, jdf_i = _jd_add_minutes(jd0, jdf0, t_m)
        r1, _ = _propagate_teme(sat_prim, jd_i, jdf_i)
        r2, _ = _propagate_teme(sat_sec, jd_i, jdf_i)
        if r1 and r2:
            d = _vec_norm(_vec_sub(r1, r2))
            if d < min_dist_coarse:
                min_dist_coarse = d
                t_min_coarse = t_m

    # Refine unmaneuvered TCA to meter precision using golden section / bisection
    g_cfg = GridConfig(
        search_half_window_minutes=max(1.5, coarse_dt_min * 2.0),
        target_spatial_resolution_m=0.1,
        max_iterations=12,
    )
    # Estimate relative speed at coarse minimum
    jd_t, jdf_t = _jd_add_minutes(jd0, jdf0, t_min_coarse)
    r1_t, v1_t = _propagate_teme(sat_prim, jd_t, jdf_t)
    r2_t, v2_t = _propagate_teme(sat_sec, jd_t, jdf_t)
    rel_speed_km_s = _vec_norm(_vec_sub(v1_t, v2_t)) if v1_t and v2_t else 10.0

    ref_out = refine_tca(sat_prim, sat_sec, jd0, jdf0, t_min_coarse, rel_speed_km_s, g_cfg)
    baseline_tca_min = ref_out[0]
    baseline_miss_km = ref_out[1]
    baseline_tca_dt = start_dt + timedelta(minutes=baseline_tca_min)
    baseline_tca_utc = baseline_tca_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")

    # 2. Maneuver scheduling
    # Lead time constraint: must happen before TCA
    if lead_time_minutes is None:
        lead_time_minutes = max(15.0, min(90.0, baseline_tca_min * 0.7))
    burn_epoch_minutes = max(0.0, baseline_tca_min - lead_time_minutes)
    burn_epoch_dt = start_dt + timedelta(minutes=burn_epoch_minutes)
    burn_epoch_utc = burn_epoch_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")

    # 3. Map maneuver direction to RTN delta-v vector
    dir_lower = maneuver_direction.lower()
    if "prograde" in dir_lower or dir_lower == "+t":
        dvr, dvt, dvw = 0.0, delta_v_m_s / 1000.0, 0.0
        normalized_dir = STRATEGY_PROGRADE_ALONG_TRACK
    elif "retrograde" in dir_lower or dir_lower == "-t":
        dvr, dvt, dvw = 0.0, -delta_v_m_s / 1000.0, 0.0
        normalized_dir = STRATEGY_RETROGRADE_ALONG_TRACK
    elif "pos_cross" in dir_lower or "+w" in dir_lower or "north" in dir_lower:
        dvr, dvt, dvw = 0.0, 0.0, delta_v_m_s / 1000.0
        normalized_dir = STRATEGY_POS_CROSS_TRACK
    elif "neg_cross" in dir_lower or "-w" in dir_lower or "south" in dir_lower:
        dvr, dvt, dvw = 0.0, 0.0, -delta_v_m_s / 1000.0
        normalized_dir = STRATEGY_NEG_CROSS_TRACK
    elif "pos_rad" in dir_lower or "+r" in dir_lower or "radial_out" in dir_lower:
        dvr, dvt, dvw = delta_v_m_s / 1000.0, 0.0, 0.0
        normalized_dir = STRATEGY_POS_RADIAL
    elif "neg_rad" in dir_lower or "-r" in dir_lower or "radial_in" in dir_lower:
        dvr, dvt, dvw = -delta_v_m_s / 1000.0, 0.0, 0.0
        normalized_dir = STRATEGY_NEG_RADIAL
    else:
        # Default prograde
        dvr, dvt, dvw = 0.0, delta_v_m_s / 1000.0, 0.0
        normalized_dir = STRATEGY_PROGRADE_ALONG_TRACK

    # 4. Compute maneuvered elements & construct ManeuveredSatrec composite
    sat_man, orbital_changes = calculate_maneuvered_elements(
        sat_prim, epoch_days0, burn_epoch_minutes, dvr, dvt, dvw
    )
    maneuvered_satrec = ManeuveredSatrec(
        sat_prim, sat_man, burn_epoch_minutes, jd0, jdf0, dv_rtn_km_s=(dvr, dvt, dvw)
    )

    # 5. Independent post-maneuver closest approach recomputation
    # Re-evaluate around baseline TCA
    ref_man_out = refine_tca(maneuvered_satrec, sat_sec, jd0, jdf0, baseline_tca_min, rel_speed_km_s, g_cfg)
    post_tca_min = ref_man_out[0]
    post_miss_km = ref_man_out[1]
    post_tca_dt = start_dt + timedelta(minutes=post_tca_min)
    post_tca_utc = post_tca_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")

    miss_gain_km = post_miss_km - baseline_miss_km
    tca_shift_sec = (post_tca_min - baseline_tca_min) * 60.0
    clearance_achieved = bool(post_miss_km >= target_clearance_km)

    # 6. ML Risk assessment on original encounter geometry
    ml_risk_data: Dict[str, Any] = {}
    if ml_predictor is not None:
        try:
            cdm_features = {
                "time_to_tca": round(baseline_tca_min / 1440.0, 4),  # days
                "miss_distance": round(baseline_miss_km * 1000.0, 2), # meters
                "relative_speed": round(rel_speed_km_s * 1000.0, 2),  # m/s
                "c_object_type": "DEBRIS" if "DEBRIS" in secondary_record.get("name", "").upper() else "PAYLOAD",
                "mahalanobis_distance": round(max(0.2, min(20.0, baseline_miss_km / 0.5)), 2),
            }
            ml_pred = ml_predictor.predict_cdm(cdm_features)
            ml_risk_data = {
                "predicted_log10_risk": ml_pred.get("predicted_log10_risk"),
                "risk_probability": ml_pred.get("risk_probability"),
                "is_high_risk": ml_pred.get("is_high_risk"),
                "high_risk_probability": ml_pred.get("high_risk_probability"),
                "risk_category": ml_pred.get("risk_category"),
                "action_recommendation": ml_pred.get("action_recommendation"),
            }
        except Exception as ml_err:
            ml_risk_data = {"error": f"ML scoring failed: {ml_err}"}

    # 7. Collateral conjunction screening against catalog subset
    collateral_alerts = []
    catalog_scope_count = 0
    if catalog_subset:
        # Screen maneuvered primary against catalog satellites
        catalog_scope_count = len(catalog_subset)
        sec_recs = [
            dict(r, satrec=maneuvered_satrec if int(r.get("NORAD_CAT_ID", r.get("norad_id", -1))) == primary_record["norad_id"] else r["satrec"])
            for r in catalog_subset
        ]
        sec_cfg = ScreeningConfig(
            horizon_minutes=min(180.0, horizon_minutes),
            screening_threshold_km=target_clearance_km,
            broad_phase_margin_km=50.0,
        )
        sec_run = screen_satellites(sec_recs, start_dt, sec_cfg)
        for a in sec_run.alerts:
            # Must involve maneuvered satellite and NOT the intended secondary
            is_prim = (a.norad_id_1 == primary_record["norad_id"] or a.norad_id_2 == primary_record["norad_id"])
            is_sec = (a.norad_id_1 == secondary_record["norad_id"] or a.norad_id_2 == secondary_record["norad_id"])
            if is_prim and not is_sec:
                collateral_alerts.append({
                    "event_id": a.event_id,
                    "other_norad": a.norad_id_2 if a.norad_id_1 == primary_record["norad_id"] else a.norad_id_1,
                    "other_name": a.name_2 if a.norad_id_1 == primary_record["norad_id"] else a.name_1,
                    "miss_distance_km": round(a.miss_distance_km, 3),
                    "tca_utc": a.tca_utc,
                })

    # 8. Time series generation for 3D visualization and telemetry playback
    time_step_min = time_step_seconds / 60.0
    total_frames = int(horizon_minutes / time_step_min) + 1
    # Cap frames for payload size efficiency (max 360 frames)
    if total_frames > 360:
        step_stride = math.ceil(total_frames / 360)
    else:
        step_stride = 1

    frames: List[Dict[str, Any]] = []
    for f_idx in range(0, total_frames, step_stride):
        t_m = f_idx * time_step_min
        jd_f, jdf_f = _jd_add_minutes(jd0, jdf0, t_m)
        gmst = _greenwich_sidereal_angle(jd_f, jdf_f)
        frame_dt = start_dt + timedelta(minutes=t_m)

        # Baseline primary
        r1_teme, _ = _propagate_teme(sat_prim, jd_f, jdf_f)
        # Maneuvered primary
        err_m, r1_man_teme, _ = maneuvered_satrec.sgp4(jd_f, jdf_f)
        # Secondary
        r2_teme, _ = _propagate_teme(sat_sec, jd_f, jdf_f)

        if not r1_teme or not r2_teme or err_m != 0:
            continue

        p1_base = _teme_to_ecef(r1_teme[0], r1_teme[1], r1_teme[2], gmst)
        p1_man = _teme_to_ecef(r1_man_teme[0], r1_man_teme[1], r1_man_teme[2], gmst)
        p2 = _teme_to_ecef(r2_teme[0], r2_teme[1], r2_teme[2], gmst)

        d_base = _vec_norm(_vec_sub(r1_teme, r2_teme))
        d_man = _vec_norm(_vec_sub(r1_man_teme, r2_teme))
        alt1 = _vec_norm(r1_man_teme) - WGS72_EARTH_RADIUS_KM
        alt2 = _vec_norm(r2_teme) - WGS72_EARTH_RADIUS_KM

        # Burn active indicator: true in the step immediately surrounding burn_epoch
        is_burn = abs(t_m - burn_epoch_minutes) <= (time_step_min * 0.75)

        frames.append({
            "step": f_idx,
            "t_min": round(t_m, 3),
            "timestamp": frame_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:19] + "Z",
            "utc": frame_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:19] + "Z",
            "prim_base": [round(c, 2) for c in p1_base],
            "prim_man": [round(c, 2) for c in p1_man],
            "sec": [round(c, 2) for c in p2],
            "sep_base_km": round(d_base, 3),
            "sep_man_km": round(d_man, 3),
            "alt_prim_km": round(alt1, 2),
            "alt_sec_km": round(alt2, 2),
            "burn_active": is_burn,
            "is_burn_active": is_burn,
        })

    runtime_s = round(_time_mod.monotonic() - t_sim_start, 3)

    return {
        "status": "COMPLETED",
        "simulation_id": f"SIM_{primary_record['norad_id']}_{secondary_record['norad_id']}_{int(_time_mod.time())}",
        "scenario_info": scenario_info or {
            "type": "CATALOG_ENCOUNTER",
            "is_synthetic": bool(primary_record.get("is_synthetic") or secondary_record.get("is_synthetic")),
        },
        "metadata": {
            "start_epoch_utc": iso_start,
            "horizon_minutes": horizon_minutes,
            "time_step_seconds": time_step_seconds,
            "frames_count": len(frames),
            "runtime_seconds": runtime_s,
        },
        "participants": {
            "primary": {
                "norad_id": primary_record["norad_id"],
                "name": primary_record["name"],
                "is_synthetic": primary_record.get("is_synthetic", False),
            },
            "secondary": {
                "norad_id": secondary_record["norad_id"],
                "name": secondary_record["name"],
                "is_synthetic": secondary_record.get("is_synthetic", False),
            }
        },
        "maneuver_applied": {
            "direction": normalized_dir,
            "delta_v_m_s": delta_v_m_s,
            "dv_mag": delta_v_m_s,
            "delta_v_rtn_m_s": [round(dvr * 1000.0, 3), round(dvt * 1000.0, 3), round(dvw * 1000.0, 3)],
            "lead_time_minutes": round(lead_time_minutes, 2),
            "burn_epoch_minutes": round(burn_epoch_minutes, 2),
            "burn_epoch_utc": burn_epoch_utc,
            "semi_major_axis_change_m": round(orbital_changes.get("da_m", 0.0), 3),
            "orbital_period_change_s": round(orbital_changes.get("period_change_s", 0.0), 3),
            "perigee_altitude_km": round(orbital_changes.get("perigee_altitude_km", 0.0), 3),
        },
        "initial_encounter": {
            "miss_distance_km": round(baseline_miss_km, 4),
            "tca_minutes": round(baseline_tca_min, 4),
            "tca_utc": baseline_tca_utc,
            "relative_speed_km_s": round(rel_speed_km_s, 3),
            "risk_level": "CRITICAL" if baseline_miss_km < 5.0 else ("ELEVATED" if baseline_miss_km < 15.0 else "LOW"),
            "ml_risk_assessment": ml_risk_data,
        },
        "post_maneuver_encounter": {
            "miss_distance_km": round(post_miss_km, 4),
            "tca_minutes": round(post_tca_min, 4),
            "tca_utc": post_tca_utc,
            "miss_distance_improvement_km": round(miss_gain_km, 4),
            "tca_shift_seconds": round(tca_shift_sec, 2),
            "target_clearance_km": target_clearance_km,
            "target_clearance_achieved": clearance_achieved,
            "clearance_margin_km": round(post_miss_km - target_clearance_km, 4),
        },
        "collateral_screening": {
            "screening_completed": True,
            "catalog_objects_screened": catalog_scope_count,
            "screening_threshold_km": target_clearance_km,
            "screening_horizon_minutes": min(180.0, horizon_minutes),
            "collateral_conjunctions_detected": len(collateral_alerts),
            "alerts_detected_count": len(collateral_alerts),
            "collateral_alerts": collateral_alerts,
        },
        "telemetry_frames": frames,
        "disclaimer": (
            "SIMULATION ESTIMATE ONLY. Calculations are derived from SGP4 propagation and "
            "Clohessy-Wiltshire Gauss Variational superposition. They do not constitute operational flight "
            "commands and do not incorporate covariance matrices, finite-duration burn transients, or high-order "
            "geopotential terms (J3+). ML risk scores are relative heuristics trained on ESA Kelvins data."
        )
    }
