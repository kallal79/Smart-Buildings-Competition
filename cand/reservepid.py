# built from smart-buildings-reserve-pid.ipynb by make_candidate.py
import os, sys
os.environ.setdefault("SB_COMPETITION_DATA_FOLDER", "D:/ml-work/sbsim/data/")
os.environ.setdefault("SB_MODULE_DIR", r"D:\ml-work\sbsim\cand\reservepid_modules")
for _p in ("D:/ml-work/sbsim/data/kaggle_evaluation", "D:/ml-work/sbsim/data"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from kaggle_evaluation import smart_buildings_inference_server as _sbis
_sbis.SmartBuildingsInferenceServer.run = lambda self, *args, **kwargs: None

import sys
from pathlib import Path
candidates = [Path('D:/ml-work/sbsim/data'), Path('D:/ml-work/sbsim/data')]
DATA_ROOT = next((p for p in candidates if (p/'smart_buildings').exists()), None)
if DATA_ROOT is None:
    raise FileNotFoundError('Attach neurips-2026-smart-buildings competition data')
sys.path.insert(0, str(DATA_ROOT))
sys.path.insert(0, str(DATA_ROOT/'kaggle_evaluation'))

# ---- next cell ----
"""Reserve PID -- an original rule-based HVAC controller for the
NeurIPS 2026 Smart Buildings challenge.

Design (built on the competition's own shipped PID reference design, with
three additions of mine):

1. Per-AHU PID loop driven by the WORST zone the handler serves. The
   comfort penalty is unbounded in the worst zone's deviation, so an
   average-driven loop can sit idle while one zone dominates the episode.
   Fan static pressure scales with control effort |u| instead of being
   pinned at maximum while the handler is active.
2. Per-zone layer: each VAV damper opens in proportion to its own zone's
   excursion from the band, and the reheat valve opens in proportion to
   the heating shortfall (full at 2 K). A zone more than 5 K outside its
   band -- the quadratic-penalty region -- gets its damper forced fully
   open.
3. Proportional economizer: recirculation is solved so the mixed air
   lands on the supply-air target, and only when free cooling beats the
   fan cost (breakeven against static pressure).
4. Hot-water loop reset against the larger of mean heating demand and
   air-side saturation (lower-quartile AHU heating effort), so the loop
   runs only as hot as the worst served demand requires.
5. The comfort band is read from each zone's own heating/cooling
   setpoint sensors, so the controller and the scorer agree on the band
   edge.
6. Schedule-aware thermal reserve: when the comfort-mode-soon flag is
   set, the controller already drives toward the comfort band, so zones
   are in band when occupants arrive instead of starting the day deep in
   the quadratic penalty region.

Only NumPy is used. No building IDs, station names, weather traces, or
hidden files are referenced; everything adapts from the building
metadata and the live observation, so the same code runs unchanged on
unseen buildings.
"""

import re
from typing import Any

import numpy as np

SUPPLY_AIR_MIN_K = 285.0
SUPPLY_AIR_MAX_K = 305.0
STATIC_PRESSURE_MAX_PA = 2000.0
MIN_STATIC_PRESSURE_PA = 200.0
# Kelvin of outside-air advantage needed per pascal of fan static pressure
# before drawing outside air is cheaper than recirculating (COP 3.5,
# fan efficiency 0.9, rho 1.2, cp 1006).
ECON_K_PER_PA = 0.00322
# Shortfall in K at which the reheat valve is fully open.
REHEAT_FULL_K = 2.0
# Mean zone shortfall in K that alone commands full hot water.
RESET_FULL_K = 4.0
# Quantile over per-handler heating efforts for the saturation term.
RESET_EFFORT_QUANTILE = 0.25
# Excursion in K beyond which a zone's damper is forced fully open.
WORST_ZONE_BOOST_K = 5.0


class ReservePIDPolicy:
    """Rule-based HVAC controller with a schedule-aware thermal reserve."""

    name = "reserve_pid"

    def __init__(
        self,
        building_meta_data,
        action_spec,
        kp: float = 0.5,
        ki: float = 0.02,
        kd: float = 0.1,
        integral_limit: float = 10.0,
        zone_damper_full_k: float = 2.0,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec

        self.comfort_temp_window = tuple(building_meta_data["comfort_temp_window"])
        self.eco_temp_window = tuple(building_meta_data["eco_temp_window"])
        self.morning_start_hour = int(building_meta_data["morning_start_hour"])
        self.evening_start_hour = int(building_meta_data["evening_start_hour"])

        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.recirculation_indices = list(building_meta_data["recirculation_indices"])
        self.zone_action_indices = building_meta_data["zone_action_indices"]
        self.field_names = [str(x) for x in building_meta_data["observation_field_names"]]
        self.field_index = {name: i for i, name in enumerate(self.field_names)}
        self.ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]

        norm = building_meta_data.get("observation_normalization_metadata", {})
        zt = norm.get("zone_air_temperature_sensor", {})
        self.zone_temp_mean = float(zt.get("sample_mean", 293.15))
        self.zone_temp_std = float(zt.get("sample_std", 1.0)) or 1.0

        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit
        self.zone_damper_full_k = zone_damper_full_k

        self._build_ahu_mapping()
        self._build_sensor_band_indices()
        self.pid_state = {
            i: {"integral": 0.0, "prev_error": 0.0} for i in range(self.n_ahu)
        }
        self._last_efforts: list[float] = []

    # -- setup -----------------------------------------------------------

    @staticmethod
    def _numeric_suffix(name: str) -> int:
        match = re.search(r"(\d+)", name)
        return int(match.group(1)) if match else 0

    def _build_ahu_mapping(self) -> None:
        zone_temp_field_index = {
            name: i
            for i, name in enumerate(self.field_names)
            if "zone_air_temperature" in name
        }
        ahu_ids = sorted(self.ahu_zone_assignments.keys(), key=self._numeric_suffix)
        self.n_ahu = len(self.temp_indices)
        if len(ahu_ids) != self.n_ahu:
            self.n_ahu = min(self.n_ahu, len(ahu_ids))
            ahu_ids = ahu_ids[: self.n_ahu]

        self.ahu_controllers: list[dict[str, Any]] = []
        for i, ahu_id in enumerate(ahu_ids):
            rooms = self.ahu_zone_assignments[ahu_id]
            zones: list[tuple[str, int, dict[str, int]]] = []
            for room in rooms:
                vav_id = room.replace("room_", "VAV_")
                vav_field = vav_id + "_zone_air_temperature_sensor"
                if vav_field in zone_temp_field_index:
                    zones.append(
                        (
                            vav_id,
                            zone_temp_field_index[vav_field],
                            self.zone_action_indices.get(vav_id, {}),
                        )
                    )
            self.ahu_controllers.append(
                {
                    "ahu_id": ahu_id,
                    "temp_idx": self.temp_indices[i],
                    "pressure_idx": (
                        self.pressure_indices[i]
                        if i < len(self.pressure_indices)
                        else None
                    ),
                    "run_discrete_idx": i,
                    "zones": zones,
                    "zone_obs_indices": [obs_idx for _, obs_idx, _ in zones],
                    "recirc_idx": (
                        self.recirculation_indices[i]
                        if i < len(self.recirculation_indices)
                        else None
                    ),
                    "oat_idx": self.field_index.get(
                        f"ahs_{ahu_id}_outside_air_temperature_sensor"
                    ),
                }
            )

        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_pressure_idx = (
            self.pressure_indices[-1]
            if len(self.pressure_indices) > self.n_ahu
            else None
        )
        self.water_discrete_idx = self.n_discrete - 1

    def _build_sensor_band_indices(self) -> None:
        """Index of each zone's own heating/cooling setpoint sensor (raw K)."""
        self._sensor_band_indices: dict[str, tuple[int | None, int | None]] = {}
        for ctrl in self.ahu_controllers:
            for vav_id, _, _ in ctrl["zones"]:
                self._sensor_band_indices[vav_id] = (
                    self.field_index.get(
                        f"{vav_id}_zone_air_heating_temperature_setpoint_sensor"
                    ),
                    self.field_index.get(
                        f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor"
                    ),
                )

    # -- observation helpers ----------------------------------------------

    def _cyclic_to_index(self, sin_value: float, cos_value: float, period: int) -> int:
        angle = np.arctan2(sin_value, cos_value)
        if angle < 0:
            angle += 2 * np.pi
        return int(np.floor(period * angle / (2 * np.pi)))

    def _hour_and_day(self, obs: np.ndarray):
        try:
            hour = self._cyclic_to_index(
                obs[self.field_index["hod_sin_000"]],
                obs[self.field_index["hod_cos_000"]],
                period=24,
            )
            day = self._cyclic_to_index(
                obs[self.field_index["dow_sin_000"]],
                obs[self.field_index["dow_cos_000"]],
                period=7,
            )
            return hour, day
        except (KeyError, IndexError):
            return 12, 0

    def _flag(self, obs: np.ndarray, name: str):
        idx = self.field_index.get(name)
        if idx is None:
            return None
        try:
            return float(obs[idx]) > 0.5
        except (IndexError, TypeError, ValueError):
            return None

    def _denormalize_zone_temp(self, normalized_value: float) -> float:
        return normalized_value * self.zone_temp_std + self.zone_temp_mean

    @staticmethod
    def _deadband_error(temp: float, low: float, high: float) -> float:
        if temp < low:
            return low - temp
        if temp > high:
            return high - temp
        return 0.0

    def _zone_band(self, obs, vav_id, target_comfort, hour, day):
        """This zone's band: the comfort window while pre-conditioning,
        otherwise the zone's own setpoint sensors (what the scorer uses),
        falling back to the schedule band."""
        if target_comfort:
            return self.comfort_temp_window
        idx = self._sensor_band_indices.get(vav_id)
        if idx is not None:
            lo_idx, hi_idx = idx
            try:
                lo = float(obs[lo_idx]) if lo_idx is not None else None
                hi = float(obs[hi_idx]) if hi_idx is not None else None
            except (IndexError, TypeError, ValueError):
                lo, hi = None, None
            if (
                lo is not None
                and hi is not None
                and np.isfinite(lo)
                and np.isfinite(hi)
                and hi > lo
            ):
                return lo, hi
        is_weekday = day < 5
        is_work_hour = self.morning_start_hour <= hour < self.evening_start_hour
        if is_weekday and is_work_hour:
            return self.comfort_temp_window
        return self.eco_temp_window

    # -- control ----------------------------------------------------------

    def _command_zones(self, continuous, zones, obs, target_comfort, hour, day):
        for vav_id, obs_idx, action_indices in zones:
            if not action_indices:
                continue
            lo, hi = self._zone_band(obs, vav_id, target_comfort, hour, day)
            zone_error = self._deadband_error(
                self._denormalize_zone_temp(obs[obs_idx]), lo, hi
            )
            damper = min(1.0, abs(zone_error) / self.zone_damper_full_k)
            if abs(zone_error) > WORST_ZONE_BOOST_K:
                damper = 1.0
            damper_idx = action_indices.get("supply_air_damper_percentage_command")
            if damper_idx is not None:
                continuous[damper_idx] = 2.0 * damper - 1.0
            reheat_idx = action_indices.get("reheat_valve_percentage_command")
            if reheat_idx is not None:
                opening = min(1.0, max(0.0, zone_error) / REHEAT_FULL_K)
                continuous[reheat_idx] = 2.0 * opening - 1.0

    def _worst_zone_error(self, obs, ctrl, target_comfort, hour, day) -> float:
        worst = 0.0
        for vav_id, obs_idx, _ in ctrl["zones"]:
            lo, hi = self._zone_band(obs, vav_id, target_comfort, hour, day)
            err = self._deadband_error(
                self._denormalize_zone_temp(obs[obs_idx]), lo, hi
            )
            if abs(err) > abs(worst):
                worst = err
        return worst

    def _recirculation(self, obs, ctrl, u: float, low: float) -> float:
        """Proportional economizer. Returns the normalized recirculation
        command; 1.0 is the ventilation cap (maximum recirculation)."""
        oat_idx = ctrl.get("oat_idx")
        if u >= 0.0 or oat_idx is None:
            return 1.0
        try:
            outside = float(obs[oat_idx])
        except (IndexError, TypeError, ValueError):
            return 1.0
        inside = float(
            np.mean(
                [
                    self._denormalize_zone_temp(obs[j])
                    for j in ctrl["zone_obs_indices"]
                ]
            )
        )
        if not np.isfinite(outside) or outside >= inside:
            return 1.0
        pressure = float(np.clip(2.0 * abs(u) - 1.0, -1.0, 1.0))
        pressure_pa = (pressure + 1.0) * 0.5 * STATIC_PRESSURE_MAX_PA
        pressure_pa = max(pressure_pa, MIN_STATIC_PRESSURE_PA)
        if (inside - outside) <= pressure_pa * ECON_K_PER_PA:
            return 1.0
        target = SUPPLY_AIR_MIN_K + (u + 1.0) * 0.5 * (
            SUPPLY_AIR_MAX_K - SUPPLY_AIR_MIN_K
        )
        target = max(target, low)
        if inside <= target:
            return 1.0
        f = (inside - target) / (inside - outside)
        recirculation = float(np.clip(1.0 - f, 0.0, 1.0))
        return 2.0 * recirculation - 1.0

    def _heating_shortfall(self, obs, target_comfort, hour, day) -> float:
        shortfalls = []
        for ctrl in self.ahu_controllers:
            for vav_id, obs_idx, _ in ctrl["zones"]:
                lo, _hi = self._zone_band(obs, vav_id, target_comfort, hour, day)
                shortfalls.append(
                    max(0.0, lo - self._denormalize_zone_temp(obs[obs_idx]))
                )
        return float(np.mean(shortfalls)) if shortfalls else 0.0

    def _water_fraction(self, shortfall: float) -> float:
        demand = shortfall / RESET_FULL_K
        saturation = 0.0
        if self._last_efforts:
            heating = [max(0.0, u) for u in self._last_efforts]
            saturation = float(np.quantile(heating, RESET_EFFORT_QUANTILE))
        return float(np.clip(max(demand, saturation), 0.0, 1.0))

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        obs = np.asarray(obs, dtype=np.float32)
        hour, day = self._hour_and_day(obs)
        comfort_now = self._flag(obs, "comfort_mode_now")
        comfort_soon = self._flag(obs, "comfort_mode_soon")
        if comfort_now is None:
            is_weekday = day < 5
            in_comfort = is_weekday and (
                self.morning_start_hour <= hour < self.evening_start_hour
            )
            precond = is_weekday and hour == self.morning_start_hour - 1
        else:
            in_comfort = bool(comfort_now)
            precond = (not comfort_now) and bool(comfort_soon)
        target_comfort = in_comfort or precond

        # -1.0 is the minimum of every normalized range: coldest supply air,
        # minimum fan, dampers at the ventilation floor, reheat shut. A slot
        # never written is therefore at rest, not at mid-range.
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        for idx in self.recirculation_indices:
            continuous[idx] = 1.0

        any_heating = False
        any_active = False
        self._last_efforts = []

        for i, ctrl in enumerate(self.ahu_controllers):
            if not ctrl["zone_obs_indices"]:
                # Zones without sensors cannot be driven blind: leave their
                # damper and reheat at mid-range, like the shipped baseline.
                for _, _, action_indices in ctrl["zones"]:
                    damper_idx = action_indices.get(
                        "supply_air_damper_percentage_command"
                    )
                    if damper_idx is not None:
                        continuous[damper_idx] = 0.0
                    reheat_idx = action_indices.get(
                        "reheat_valve_percentage_command"
                    )
                    if reheat_idx is not None:
                        continuous[reheat_idx] = 0.0
                continue

            self._command_zones(
                continuous, ctrl["zones"], obs, target_comfort, hour, day
            )
            error = self._worst_zone_error(
                obs, ctrl, target_comfort, hour, day
            )

            state = self.pid_state[i]
            if error == 0.0:
                state["integral"] *= 0.5
                state["prev_error"] = 0.0
                continuous[ctrl["temp_idx"]] = -1.0
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = -1.0
                if ctrl.get("recirc_idx") is not None:
                    continuous[ctrl["recirc_idx"]] = 1.0
                discrete[ctrl["run_discrete_idx"]] = 0
                continue

            state["integral"] = float(
                np.clip(
                    state["integral"] + error,
                    -self.integral_limit,
                    self.integral_limit,
                )
            )
            derivative = error - state["prev_error"]
            state["prev_error"] = error

            u = float(
                np.clip(
                    self.kp * error + self.ki * state["integral"] + self.kd * derivative,
                    -1.0,
                    1.0,
                )
            )

            continuous[ctrl["temp_idx"]] = u
            self._last_efforts.append(u)
            if ctrl["pressure_idx"] is not None:
                continuous[ctrl["pressure_idx"]] = float(
                    np.clip(2.0 * abs(u) - 1.0, -1.0, 1.0)
                )
            discrete[ctrl["run_discrete_idx"]] = 1

            if ctrl.get("recirc_idx") is not None:
                low = (
                    self.comfort_temp_window[0]
                    if target_comfort
                    else self.eco_temp_window[0]
                )
                continuous[ctrl["recirc_idx"]] = self._recirculation(
                    obs, ctrl, u, low
                )

            any_active = True
            if error > 0:
                any_heating = True

        if self.water_temp_idx is not None:
            continuous[self.water_temp_idx] = 1.0 if any_heating else -1.0
        if self.water_pressure_idx is not None:
            continuous[self.water_pressure_idx] = 1.0 if any_active else -1.0
        if 0 <= self.water_discrete_idx < self.n_discrete:
            discrete[self.water_discrete_idx] = 1 if any_active else 0

        if any_heating and self.water_temp_idx is not None:
            shortfall = self._heating_shortfall(obs, target_comfort, hour, day)
            frac = self._water_fraction(shortfall)
            continuous[self.water_temp_idx] = np.float32(2.0 * frac - 1.0)

        return {"continuous_action": continuous, "discrete_action": discrete}

# ---- next cell ----
from kaggle_evaluation import smart_buildings_inference_server

class SubmissionPolicy(ReservePIDPolicy, smart_buildings_inference_server.Policy):
    pass

smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(competition_data_folder=str(DATA_ROOT))
