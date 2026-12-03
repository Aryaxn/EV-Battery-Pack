#!/usr/bin/env python3
"""
LAYER 2 - ANALYTICS: MQTT Subscriber + AI/Physics Engine + SQLite Persistence
==============================================================================
Receives Layer 1 telemetry and turns it into a "digital twin" state:

  1. EKF State of Charge (1-RC Thevenin model) with 95% confidence interval
  2. Coulomb-counting SOC benchmark
  3. State of Health via Arrhenius thermal-aging model
  4. Remaining Useful Life (cycles until 80% SOH)
  5. Safety interlocks + Z-score anomaly detection (simulated contactor, fan, buzzer, LED)

Every enriched frame is (a) stored in SQLite and (b) re-published to STATE_TOPIC.

Run:   python layer2_analytics_engine.py
Reads: .env  (MQTT_*, topics, SQLITE_PATH, safety thresholds, EKF noise, ...)
"""

import json
import math
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import paho.mqtt.client as mqtt
from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")


def env_bool(name, default=False):
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def env_float(name, default):
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return float(default)


# =====================================================================
# 1. AI & PHYSICS MODELS  (originally ai_engine.py)
# =====================================================================
def ocv_from_soc(soc: float) -> float:
    """NMC open-circuit voltage (V) vs SOC. Keep identical to Layer 1."""
    s = min(max(soc, 0.001), 0.999)
    ocv = (3.05 + 1.45 * s - 1.82 * s**2 + 2.50 * s**3 - 1.25 * s**4
           + 0.035 * math.log(s) - 0.025 * math.log(1.0 - s))
    return float(np.clip(ocv, 2.70, 4.25))


def docv_dsoc(soc: float) -> float:
    """Analytical d(OCV)/d(SOC) - the EKF measurement Jacobian."""
    s = min(max(soc, 0.01), 0.99)
    d = (1.45 - 3.64 * s + 7.50 * s**2 - 5.00 * s**3 + 0.035 / s + 0.025 / (1.0 - s))
    return float(np.clip(d, 0.1, 15.0))


class ExtendedKalmanFilterBMS:
    """EKF on x = [SOC, V_rc]. Terminal voltage: Vt = OCV(SOC) - I*R0 - V_rc."""

    def __init__(self, capacity_ah=60.0, r0=0.0016, r1=0.0011, c1=12000.0,
                 initial_soc=0.90, dt=1.0, q_soc=1e-6, q_vrc=1e-5, r_sensor=2.5e-5):
        self.capacity_coulombs = capacity_ah * 3600.0
        self.r0, self.r1, self.c1, self.dt = r0, r1, c1, dt
        self.tau = r1 * c1
        self.x = np.array([[initial_soc], [0.0]])
        self.P = np.diag([1e-4, 1e-4])
        self.Q = np.diag([q_soc, q_vrc])
        self.R = np.array([[r_sensor]])

    def step(self, current_a: float, measured_voltage_v: float) -> Dict[str, Any]:
        alpha = math.exp(-self.dt / self.tau) if self.tau > 0 else 0.0
        beta = self.r1 * (1.0 - alpha)

        eta = 0.99 if current_a < 0 else 1.0  # charge efficiency
        soc_pred = min(max(self.x[0, 0] - self.dt * current_a * eta / self.capacity_coulombs, 0.0), 1.0)
        vrc_pred = alpha * self.x[1, 0] + beta * current_a
        x_minus = np.array([[soc_pred], [vrc_pred]])

        F = np.array([[1.0, 0.0], [0.0, alpha]])
        P_minus = F @ self.P @ F.T + self.Q

        v_pred = ocv_from_soc(soc_pred) - current_a * self.r0 - vrc_pred
        H = np.array([[docv_dsoc(soc_pred), -1.0]])
        residual = measured_voltage_v - v_pred
        S = H @ P_minus @ H.T + self.R
        K = P_minus @ H.T @ np.linalg.inv(S)

        self.x = x_minus + K * residual
        self.x[0, 0] = float(np.clip(self.x[0, 0], 0.0, 1.0))
        self.P = (np.eye(2) - K @ H) @ P_minus

        sigma = math.sqrt(max(self.P[0, 0], 1e-9))
        soc = float(self.x[0, 0])
        return {
            "soc": soc,
            "v_rc": float(self.x[1, 0]),
            "residual_v": float(residual),
            "sigma_soc": sigma,
            "ci_lower": float(np.clip(soc - 1.96 * sigma, 0.0, 1.0)),
            "ci_upper": float(np.clip(soc + 1.96 * sigma, 0.0, 1.0)),
        }


class CoulombCounter:
    """Plain ampere-hour integration (benchmark for the EKF)."""

    def __init__(self, capacity_ah=60.0, initial_soc=0.90):
        self.capacity_ah, self.soc = capacity_ah, initial_soc

    def step(self, current_a: float, dt_seconds: float = 1.0) -> float:
        self.soc = float(np.clip(self.soc - (current_a * dt_seconds / 3600.0) / self.capacity_ah, 0.0, 1.0))
        return self.soc


class SOHEstimator:
    """Arrhenius thermal-aging State-of-Health model (starts at 120 cycles / 98.4%)."""

    def __init__(self, nominal_capacity_ah=60.0, nominal_r0_mohm=1.6):
        self.nominal_capacity_ah = nominal_capacity_ah
        self.throughput_ah = 0.0
        self.equivalent_cycles = 120.0
        self.current_soh = 98.4

    def update(self, current_a: float, pack_temp_c: float, dt_seconds: float = 1.0) -> Dict[str, Any]:
        delta_ah = abs(current_a) * (dt_seconds / 3600.0) / 2.0
        self.throughput_ah += delta_ah
        self.equivalent_cycles += delta_ah / self.nominal_capacity_ah

        t_k = max(pack_temp_c + 273.15, 250.0)
        thermal = math.exp(-(35000.0 / 8.314) * (1.0 / t_k - 1.0 / 298.15))
        fade = 0.20 * (self.equivalent_cycles / 2500.0) * float(np.clip(thermal, 0.5, 4.0))
        self.current_soh = round(float(max(100.0 - fade * 100.0, 65.0)), 2)
        return {"soh_percent": self.current_soh, "equivalent_cycles": round(self.equivalent_cycles, 2)}


class RULPredictor:
    """Cycles remaining until SOH crosses the end-of-life threshold."""

    def __init__(self, eol_soh_threshold=80.0, nominal_cycle_life=2500.0):
        self.eol_threshold, self.nominal_life = eol_soh_threshold, nominal_cycle_life

    def predict(self, current_soh: float, current_cycle: float) -> Dict[str, Any]:
        gradient = max((100.0 - current_soh) / max(current_cycle, 10.0), 0.0075)
        rem = int(round(max(current_soh - self.eol_threshold, 0.0) / gradient))
        return {"remaining_cycles": rem, "estimated_eol_cycle": int(current_cycle + rem),
                "eol_threshold_pct": self.eol_threshold}


class SafetyInterlockSystem:
    """Rule-based + statistical safety monitor driving simulated hardware responses."""

    def __init__(self, temp_warning_c=40.0, temp_critical_c=45.0,
                 delta_v_warning_mv=50.0, delta_v_critical_mv=100.0,
                 cell_min_v=2.85, cell_max_v=4.22,
                 max_discharge_current_a=180.0, max_charge_current_a=100.0,
                 z_score_threshold=2.8):
        self.temp_warning, self.temp_critical = temp_warning_c, temp_critical_c
        self.dv_warning, self.dv_critical = delta_v_warning_mv, delta_v_critical_mv
        self.cell_min, self.cell_max = cell_min_v, cell_max_v
        self.max_discharge_i, self.max_charge_i = max_discharge_current_a, max_charge_current_a
        self.z_thresh = z_score_threshold
        self.last_soc: Optional[float] = None
        self.incident_history: List[Dict[str, Any]] = []

    def evaluate(self, pack_temp_c, cell_voltages, cell_temps, current_a, soc_now,
                 hottest_temp_c=None) -> Dict[str, Any]:
        flags: List[str] = []
        recs: List[str] = []
        triggers: List[str] = []
        status, tripped = "NORMAL", False

        eval_t = hottest_temp_c if hottest_temp_c is not None else pack_temp_c
        max_v = max(cell_voltages) if cell_voltages else 0.0
        min_v = min(cell_voltages) if cell_voltages else 0.0
        dv_mv = (max_v - min_v) * 1000.0

        # 1. Temperature
        if eval_t >= self.temp_critical:
            status, tripped = "CRITICAL", True
            flags.append(f"THERMAL RUNAWAY INTERLOCK: Peak temp {eval_t:.1f}C exceeds {self.temp_critical}C limit!")
            triggers.append("THERMAL_RUNAWAY")
            recs += ["EMERGENCY: Immediate high-voltage contactor opening enforced.",
                     "CHILLER: Auxiliary liquid cooling loop activated at 100% capacity."]
        elif eval_t >= self.temp_warning:
            status = "WARNING"
            flags.append(f"Thermal Advisory: Cell temp {eval_t:.1f}C above nominal threshold.")
            triggers.append("THERMAL_ADVISORY")
            recs.append("COOLING: Ramp up circulating pump duty cycle to 75%.")

        # 2. Cell imbalance
        if dv_mv >= self.dv_critical:
            status, tripped = "CRITICAL", True
            flags.append(f"SEVERE CELL IMBALANCE: dV {dv_mv:.1f}mV exceeds {self.dv_critical}mV interlock cutoff!")
            triggers.append("CELL_IMBALANCE_CRITICAL")
            recs.append("SAFETY TRIP: Inhibit high-power charge/discharge to prevent cell degradation.")
        elif dv_mv >= self.dv_warning and status != "CRITICAL":
            status = "WARNING"
            flags.append(f"Cell Imbalance Advisory: dV {dv_mv:.1f}mV exceeds advisory limit.")
            triggers.append("CELL_IMBALANCE_WARNING")
            recs.append("PASSIVE SHUNT: Bleed excess charge from top-voltage cells.")

        # 3. Over-current
        if current_a > self.max_discharge_i:
            status, tripped = "CRITICAL", True
            flags.append(f"OVERCURRENT DISCHARGE: {current_a:.1f}A exceeds safe limit ({self.max_discharge_i}A)!")
            triggers.append("OVERCURRENT_DISCHARGE")
            recs.append("CURRENT THROTTLE: Force immediate inverter current derate to 0A.")
        elif current_a < -self.max_charge_i:
            status, tripped = "CRITICAL", True
            flags.append(f"OVERCURRENT REGEN CHARGE: {abs(current_a):.1f}A exceeds safe limit ({self.max_charge_i}A)!")
            triggers.append("OVERCURRENT_CHARGE")
            recs.append("REGEN INHIBIT: Engage friction braking and disconnect charge contactor.")

        # Rapid SOC drop without matching discharge current -> possible micro-short
        if self.last_soc is not None:
            drop = (self.last_soc - soc_now) * 100.0
            if drop > 0.15 and current_a < 40.0:
                flags.append(f"ANOMALY: Rapid uncharacteristic SOC drop (-{drop:.2f}%). Potential micro-short.")
                if status == "NORMAL":
                    status = "WARNING"
                triggers.append("RAPID_SOC_DROP")
                recs.append("ISOLATION TEST: Schedule high-voltage insulation test.")
        self.last_soc = soc_now

        # 4. Cell voltage limits
        if cell_voltages and min_v < self.cell_min:
            status, tripped = "CRITICAL", True
            flags.append(f"CELL UNDERVOLTAGE: Min cell {min_v:.3f}V (< {self.cell_min}V cutoff).")
            triggers.append("UNDERVOLTAGE")
        elif cell_voltages and max_v > self.cell_max:
            status, tripped = "CRITICAL", True
            flags.append(f"CELL OVERVOLTAGE: Max cell {max_v:.3f}V (> {self.cell_max}V cutoff).")
            triggers.append("OVERVOLTAGE")

        # 5. Z-score outliers
        if len(cell_voltages) >= 4:
            arr = np.array(cell_voltages)
            std = np.std(arr)
            if std > 0.003:
                for idx, z in enumerate((arr - np.mean(arr)) / std):
                    if abs(z) >= self.z_thresh:
                        flags.append(f"STATISTICAL OUTLIER: Cell #{idx + 1} {cell_voltages[idx]:.3f}V (Z {z:+.2f}).")
                        if status == "NORMAL":
                            status = "WARNING"
                        triggers.append("STATISTICAL_OUTLIER")
                        recs.append(f"INSPECTION: Check internal resistance on Cell #{idx + 1}.")

        # 6. Simulated hardware responses
        if status == "CRITICAL" or tripped:
            hw = {"contactor_relay_open": True, "cooling_fan_relay": "MAX_100%",
                  "current_throttling": "SHUTDOWN_0%", "buzzer_active": True,
                  "warning_led": "RED", "hvac_coolant_demand_pct": 100}
        elif status == "WARNING":
            hw = {"contactor_relay_open": False, "cooling_fan_relay": "MED_75%",
                  "current_throttling": "THROTTLED_50%", "buzzer_active": False,
                  "warning_led": "AMBER", "hvac_coolant_demand_pct": 75}
        else:
            hw = {"contactor_relay_open": False,
                  "cooling_fan_relay": "LOW_25%" if eval_t > 32.0 else "OFF",
                  "current_throttling": "UNRESTRICTED", "buzzer_active": False,
                  "warning_led": "GREEN", "hvac_coolant_demand_pct": 25}
            recs.append("NOMINAL: Battery pack operating inside validated safety envelope. All contactors closed.")

        if triggers:
            self.incident_history.insert(0, {
                "timestamp": datetime.now(timezone.utc).isoformat(), "status": status,
                "triggers": triggers, "peak_temp_c": round(eval_t, 1),
                "delta_v_mv": round(dv_mv, 1), "current_a": round(current_a, 1),
                "hardware_responses": hw})
            self.incident_history = self.incident_history[:50]

        return {"status": status, "interlock_tripped": tripped, "delta_v_mv": round(dv_mv, 2),
                "max_cell_v": round(max_v, 3), "min_cell_v": round(min_v, 3),
                "eval_temp_c": round(eval_t, 1), "messages": flags, "hardware_interlocks": hw,
                "safety_recommendations": recs, "incident_triggers": triggers,
                "incident_history": self.incident_history}


# =====================================================================
# 2. PERSISTENCE  (originally part of mqtt_logger.py)
# =====================================================================
class ProductionDatabaseLogger:
    def __init__(self, db_path: str, table_name: str):
        self.db_path = db_path
        self.table = table_name
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.execute("PRAGMA journal_mode=WAL")  # lets the dashboard read while we write
        return conn

    def _init_db(self):
        conn = self._connect()
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {self.table} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL, pack_id TEXT NOT NULL,
                cycle_seconds INTEGER, mode TEXT,
                pack_voltage REAL NOT NULL, pack_current REAL NOT NULL,
                pack_temp REAL NOT NULL, ambient_temp REAL NOT NULL,
                hottest_cell_temp REAL NOT NULL, hottest_cell_id TEXT,
                delta_v_mv REAL NOT NULL,
                soc_coulomb REAL NOT NULL, soc_ekf REAL NOT NULL,
                soc_ci_lower REAL NOT NULL, soc_ci_upper REAL NOT NULL,
                soh_percent REAL NOT NULL, rul_remaining_cycles INTEGER NOT NULL,
                interlock_status TEXT NOT NULL, interlock_tripped INTEGER NOT NULL,
                hardware_interlocks TEXT, warning_flags TEXT, safety_recommendations TEXT,
                raw_cell_voltages TEXT, raw_cell_temps TEXT
            )""")
        conn.execute(f"CREATE INDEX IF NOT EXISTS idx_timestamp ON {self.table} (timestamp)")
        conn.execute(f"CREATE INDEX IF NOT EXISTS idx_interlock ON {self.table} (interlock_status)")
        conn.commit()
        conn.close()
        print(f"[SQLite] Ready: '{self.db_path}' table '{self.table}'")

    def insert(self, r: dict):
        conn = self._connect()
        conn.execute(f"""
            INSERT INTO {self.table} (
                timestamp, pack_id, cycle_seconds, mode, pack_voltage, pack_current, pack_temp,
                ambient_temp, hottest_cell_temp, hottest_cell_id, delta_v_mv,
                soc_coulomb, soc_ekf, soc_ci_lower, soc_ci_upper, soh_percent, rul_remaining_cycles,
                interlock_status, interlock_tripped, hardware_interlocks, warning_flags,
                safety_recommendations, raw_cell_voltages, raw_cell_temps
            ) VALUES ({','.join('?' * 24)})""", (
            r["timestamp"], r["pack_id"], r["cycle_seconds"], r["mode"],
            r["pack_voltage_v"], r["pack_current_a"], r["pack_temp_c"], r["ambient_temp_c"],
            r["hottest_cell_temp_c"], r["hottest_cell_id"], r["delta_v_mv"],
            r["soc_coulomb"], r["soc_ekf"], r["soc_ci_lower"], r["soc_ci_upper"],
            r["soh_percent"], r["rul_remaining_cycles"],
            r["interlock_status"], 1 if r["interlock_tripped"] else 0,
            json.dumps(r["hardware_interlocks"]), json.dumps(r["warning_flags"]),
            json.dumps(r["safety_recommendations"]),
            json.dumps(r["cell_voltages"]), json.dumps(r["cell_temps"])))
        conn.commit()
        conn.close()


# =====================================================================
# 3. DIGITAL TWIN PIPELINE: telemetry in -> enriched state out
# =====================================================================
class DigitalTwinPipeline:
    def __init__(self):
        cap = env_float("NOMINAL_CAPACITY_AH", 60.0)
        r0_mohm = env_float("INTERNAL_RESISTANCE_MOHM", 1.6)

        self.ekf = ExtendedKalmanFilterBMS(
            capacity_ah=cap, r0=r0_mohm / 1000.0, r1=0.0011, c1=12000.0, initial_soc=0.90, dt=1.0,
            q_soc=env_float("EKF_Q_SOC", 1e-6), q_vrc=env_float("EKF_Q_VRC", 1e-5),
            r_sensor=env_float("EKF_R_SENSOR", 2.5e-5))
        self.coulomb = CoulombCounter(cap, 0.90)
        self.soh = SOHEstimator(cap, r0_mohm)
        self.rul = RULPredictor(env_float("RUL_EOL_SOH_PCT", 80.0), env_float("NOMINAL_CYCLE_LIFE", 2500))
        self.interlock = SafetyInterlockSystem(
            temp_warning_c=env_float("TEMP_WARNING_C", 40.0),
            temp_critical_c=env_float("TEMP_CRITICAL_C", 45.0),
            delta_v_warning_mv=env_float("VOLTAGE_DELTA_WARNING_MV", 50.0),
            delta_v_critical_mv=env_float("VOLTAGE_DELTA_CRITICAL_MV", 100.0),
            cell_min_v=env_float("CELL_MIN_V", 2.85), cell_max_v=env_float("CELL_MAX_V", 4.22),
            max_discharge_current_a=env_float("MAX_DISCHARGE_CURRENT_A", 180.0),
            max_charge_current_a=env_float("MAX_CHARGE_CURRENT_A", 100.0),
            z_score_threshold=env_float("Z_SCORE_THRESHOLD", 2.8))

        db_path = os.getenv("SQLITE_PATH", "battery_production.db")
        if not os.path.isabs(db_path):
            db_path = str(BASE_DIR / db_path)  # same file for Layer 2 and Layer 3 regardless of cwd
        self.db = ProductionDatabaseLogger(db_path, os.getenv("TABLE_NAME", "battery_logs"))

    def process_frame(self, t: dict) -> dict:
        current_a = float(t["pack_current_a"])
        pack_v = float(t["pack_voltage_v"])
        pack_temp = float(t["pack_temp_c"])
        hottest = float(t.get("hottest_cell_temp_c", pack_temp))
        cell_v = [float(v) for v in t.get("cell_voltages", [])]
        cell_t = [float(x) for x in t.get("cell_temps", [])]
        avg_cell_v = pack_v / (len(cell_v) if cell_v else 4)

        ekf = self.ekf.step(current_a, avg_cell_v)
        soc_cc = self.coulomb.step(current_a, 1.0)
        soh = self.soh.update(current_a, pack_temp, 1.0)
        rul = self.rul.predict(soh["soh_percent"], soh["equivalent_cycles"])
        safety = self.interlock.evaluate(pack_temp, cell_v, cell_t, current_a, ekf["soc"], hottest)

        rec = {
            "timestamp": t.get("timestamp", datetime.now(timezone.utc).isoformat()),
            "pack_id": t.get("pack_id", "EV-BAT-4S-MODULE-01"),
            "cycle_seconds": t.get("cycle_seconds", 0),
            "mode": t.get("mode", "CRUISING"),
            "pack_voltage_v": pack_v, "pack_current_a": current_a, "pack_temp_c": pack_temp,
            "ambient_temp_c": float(t.get("ambient_temp_c", 25.0)),
            "hottest_cell_temp_c": hottest, "hottest_cell_id": t.get("hottest_cell_id", "CELL-01"),
            "delta_v_mv": safety["delta_v_mv"],
            "soc_coulomb": round(soc_cc, 4), "soc_ekf": round(ekf["soc"], 4),
            "soc_ci_lower": round(ekf["ci_lower"], 4), "soc_ci_upper": round(ekf["ci_upper"], 4),
            "soh_percent": soh["soh_percent"], "rul_remaining_cycles": rul["remaining_cycles"],
            "rul_trajectory": rul,
            "interlock_status": safety["status"], "interlock_tripped": safety["interlock_tripped"],
            "hardware_interlocks": safety["hardware_interlocks"],
            "warning_flags": safety["messages"],
            "safety_recommendations": safety["safety_recommendations"],
            "cell_voltages": cell_v, "cell_temps": cell_t,
        }
        self.db.insert(rec)
        return rec


# =====================================================================
# 4. MQTT SUBSCRIBER
# =====================================================================
def make_client(client_id: str) -> mqtt.Client:
    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
    except AttributeError:  # paho-mqtt 1.x
        client = mqtt.Client(client_id=client_id)
    user, pw = os.getenv("MQTT_USERNAME"), os.getenv("MQTT_PASSWORD")
    if user and pw:
        client.username_pw_set(user, pw)
    if env_bool("MQTT_USE_TLS"):
        client.tls_set()
    return client


def main():
    host = os.getenv("MQTT_HOST", "broker.hivemq.com")
    port = int(env_float("MQTT_PORT", 1883))
    in_topic = os.getenv("TELEMETRY_TOPIC", "ev/battery/telemetry")
    out_topic = os.getenv("STATE_TOPIC", "ev/battery/state")

    print("=" * 72)
    print(" LAYER 2 - ANALYTICS: MQTT subscriber, AI engine & SQLite logger")
    print("=" * 72)

    pipeline = DigitalTwinPipeline()
    client = make_client(f"{os.getenv('MQTT_CLIENT_PREFIX', 'ev_digital_twin')}_engine_{int(time.time())}")

    def on_connect(c, userdata, flags, rc, properties=None):
        failed = rc.is_failure if hasattr(rc, "is_failure") else rc != 0
        if failed:
            print(f"[MQTT] Connection failed: {rc}")
            return
        print(f"[MQTT] Connected. Subscribing to '{in_topic}'")
        c.subscribe(in_topic, qos=1)  # re-subscribes automatically after reconnects

    def on_message(c, userdata, msg):
        try:
            enriched = pipeline.process_frame(json.loads(msg.payload.decode("utf-8")))
            c.publish(out_topic, json.dumps(enriched), qos=0)

            st = enriched["interlock_status"]
            icon = "CRITICAL" if st == "CRITICAL" else ("WARNING " if st == "WARNING" else "NORMAL  ")
            relay = "OPEN [TRIPPED]" if enriched["hardware_interlocks"].get("contactor_relay_open") else "CLOSED"
            print(f"[{enriched['timestamp'][11:19]}] {icon} | {enriched['pack_voltage_v']:5.2f}V | "
                  f"{enriched['pack_current_a']:+6.1f}A | {enriched['pack_temp_c']:4.1f}C | "
                  f"dV {enriched['delta_v_mv']:5.1f}mV | SOC {enriched['soc_ekf'] * 100:5.1f}% "
                  f"(coulomb {enriched['soc_coulomb'] * 100:5.1f}%) | SOH {enriched['soh_percent']:.1f}% | "
                  f"RUL {enriched['rul_remaining_cycles']} cyc | Relay {relay}")
            for flag in enriched["warning_flags"]:
                print(f"     FLAG: {flag}")
        except Exception as e:
            print(f"[Engine Error] {e}")

    client.on_connect = on_connect
    client.on_message = on_message

    print(f"[MQTT] Connecting to {host}:{port} ...")
    try:
        client.connect(host, port, keepalive=60)
        print("[MQTT] Waiting for telemetry. Ctrl+C to stop.")
        client.loop_forever()
    except KeyboardInterrupt:
        print("\n[Engine] Stopped.")
    except Exception as e:
        print(f"[MQTT ERROR] {e}")
    finally:
        client.disconnect()


if __name__ == "__main__":
    main()