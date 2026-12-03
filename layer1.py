#!/usr/bin/env python3
"""
LAYER 1 - EDGE: Physical Battery Pack + Sensor Simulator
=========================================================
Simulates a 4-cell NMC series module and publishes 1 Hz JSON telemetry over MQTT.

  Cell voltages, pack current, cell temperatures, ambient temperature
  Drive modes: ACCELERATING, CRUISING, REGEN_BRAKING, THERMAL_SPIKE, CELL_IMBALANCE
  Modes auto-rotate every ~3 minutes so the dashboard shows every alert type.

Run:   python layer1_edge_simulator.py
Reads: .env  (MQTT_*, TELEMETRY_TOPIC, battery pack settings, SIM_INTERVAL_S)
"""

import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import paho.mqtt.client as mqtt
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")


def env_bool(name, default=False):
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def env_float(name, default):
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return float(default)


def ocv_from_soc(soc: float) -> float:
    """NMC open-circuit voltage curve.
    IMPORTANT: this must stay identical to ocv_from_soc() in layer2_analytics_engine.py,
    otherwise the Kalman filter in Layer 2 sees a constant voltage error and drifts."""
    s = min(max(soc, 0.001), 0.999)
    ocv = (3.05 + 1.45 * s - 1.82 * s**2 + 2.50 * s**3 - 1.25 * s**4
           + 0.035 * math.log(s) - 0.025 * math.log(1.0 - s))
    return min(max(ocv, 2.70), 4.25)


class BatteryPackSimulator:
    def __init__(self):
        self.num_cells = int(env_float("NUM_CELLS", 4))
        self.cell_ids = [f"CELL-{i + 1:02d}" for i in range(self.num_cells)]
        self.capacity_ah = env_float("NOMINAL_CAPACITY_AH", 60.0)
        self.nominal_r_mohm = env_float("INTERNAL_RESISTANCE_MOHM", 1.6)
        self.ambient_temp = env_float("AMBIENT_TEMP_C", 25.0)

        self.soc = 0.90
        self.pack_temp_c = self.ambient_temp + 3.0
        self.cycle_seconds = 0
        self.cell_soc = [self.soc + random.uniform(-0.003, 0.003) for _ in range(self.num_cells)]
        self.cell_temps = [self.pack_temp_c + random.uniform(-0.3, 0.3) for _ in range(self.num_cells)]
        self.cell_r_mohm = [self.nominal_r_mohm * random.uniform(0.98, 1.02) for _ in range(self.num_cells)]

        # 1-RC polarization per cell (same R1/C1 as the Layer 2 model, so the twin matches the "real" pack)
        self.r1, self.c1 = 0.0011, 12000.0
        self.v_rc = [0.0] * self.num_cells
        self.cooling_w_per_k = env_float("COOLING_W_PER_K", 150.0)

        self.mode = "CRUISING"
        self.stress_timer = 0
        self.stress_active = False

    def set_mode(self, mode: str):
        self.mode = mode
        print(f"\n[Simulator] Drive mode -> {mode}")

    def _current(self) -> float:
        t = self.cycle_seconds
        if self.mode == "ACCELERATING":
            return 150.0 + 35.0 * math.sin(t * 0.4) + random.uniform(-4, 4)
        if self.mode == "CRUISING":
            return 45.0 + 8.0 * math.sin(t * 0.15) + random.uniform(-2.5, 2.5)
        if self.mode == "REGEN_BRAKING":
            return float(min(max(-55.0 - 15.0 * math.sin(t * 0.6), -80.0), -10.0))
        if self.mode == "THERMAL_SPIKE":
            return 75.0 + 15.0 * math.sin(t * 0.2)
        if self.mode == "CELL_IMBALANCE":
            return 60.0 + 10.0 * math.sin(t * 0.2)
        if self.mode == "IDLE":
            return random.uniform(0.2, 0.5)
        return 45.0

    def step(self) -> dict:
        """Advance the physics by 1 s and return one telemetry frame."""
        self.cycle_seconds += 1
        current_a = self._current()

        # --- pack SOC (Coulomb counting) ---
        delta_soc = -(current_a * 1.0) / (self.capacity_ah * 3600.0)
        self.soc = float(min(max(self.soc + delta_soc, 0.05), 1.0))

        # --- random thermal stress events (~every 75 s) ---
        self.stress_timer += 1
        if self.stress_timer > 75 and not self.stress_active:
            if random.random() < 0.35:
                self.stress_active = True
                print("[INJECTION] Random thermal stress event started")
        elif self.stress_timer > 95 and self.stress_active:
            self.stress_active = False
            self.stress_timer = 0
            print("[INJECTION] Random thermal stress event ended")

        # --- individual cell SOC ---
        for i in range(self.num_cells):
            d = delta_soc * random.uniform(0.996, 1.004)
            if self.mode == "CELL_IMBALANCE" and i == 1:
                d -= 0.0028  # Cell-02 drains faster
            self.cell_soc[i] = float(min(max(self.cell_soc[i] + d, 0.04), 1.0))
        if self.mode != "CELL_IMBALANCE":  # simulated passive balancing bleeds cells back to the mean
            mean_soc = sum(self.cell_soc) / self.num_cells
            self.cell_soc = [s_ + 0.02 * (mean_soc - s_) for s_ in self.cell_soc]

        # --- cell voltages: V = OCV(SOC) - I*R - V_rc + sensor noise ---
        alpha = math.exp(-1.0 / (self.r1 * self.c1))
        cell_voltages = []
        for i in range(self.num_cells):
            r_ohm = self.cell_r_mohm[i] / 1000.0
            if self.mode == "CELL_IMBALANCE" and i == 1:
                r_ohm = 0.0068  # weak cell: high resistance
            self.v_rc[i] = alpha * self.v_rc[i] + self.r1 * (1.0 - alpha) * current_a
            v = ocv_from_soc(self.cell_soc[i]) - current_a * r_ohm - self.v_rc[i] + random.gauss(0, 0.0015)
            cell_voltages.append(round(float(v), 4))
        pack_voltage = round(sum(cell_voltages), 3)

        # --- electro-thermal model ---
        pack_r = sum(self.cell_r_mohm) / 1000.0
        joule_w = current_a**2 * pack_r
        cooling_w = self.cooling_w_per_k * (self.pack_temp_c - self.ambient_temp)
        temp_rise = (joule_w - cooling_w) / 18000.0
        if self.stress_active:
            temp_rise += 0.45
        self.pack_temp_c = float(min(max(self.pack_temp_c + temp_rise, 15.0), 75.0))

        cells_detail = []
        for i in range(self.num_cells):
            if self.mode == "THERMAL_SPIKE" and i == 2:
                self.cell_temps[i] = min(68.5, self.cell_temps[i] + 1.15)
            elif self.stress_active and i == 2:
                self.cell_temps[i] = min(54.0, self.cell_temps[i] + 0.6)
            else:
                self.cell_temps[i] = round(self.pack_temp_c + random.uniform(-0.3, 0.3), 2)
            cells_detail.append({
                "cell_id": self.cell_ids[i],
                "voltage_v": cell_voltages[i],
                "temperature_c": round(self.cell_temps[i], 2),
                "soc_percent": round(self.cell_soc[i] * 100.0, 2),
                "internal_resistance_mohm": round(self.cell_r_mohm[i], 2),
            })

        hottest = max(range(self.num_cells), key=lambda k: self.cell_temps[k])
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "pack_id": "EV-BAT-4S-MODULE-01",
            "cycle_seconds": self.cycle_seconds,
            "mode": self.mode,
            "pack_voltage_v": pack_voltage,
            "pack_current_a": round(current_a, 2),
            "pack_temp_c": round(self.pack_temp_c, 2),
            "ambient_temp_c": round(self.ambient_temp, 1),
            "hottest_cell_temp_c": round(self.cell_temps[hottest], 2),
            "hottest_cell_id": self.cell_ids[hottest],
            "pack_soc_simulated": round(self.soc, 4),
            "delta_v_mv": round((max(cell_voltages) - min(cell_voltages)) * 1000.0, 2),
            "cells": cells_detail,
            "cell_voltages": cell_voltages,
            "cell_temps": [round(t, 2) for t in self.cell_temps],
            "thermal_stress_injected": self.stress_active or self.mode == "THERMAL_SPIKE",
        }


# Scripted demo timeline (second -> mode). Loops every 185 s.
SCHEDULE = {35: "ACCELERATING", 65: "CRUISING", 95: "REGEN_BRAKING",
            125: "THERMAL_SPIKE", 155: "CELL_IMBALANCE", 185: "CRUISING"}


def make_client(client_id: str) -> mqtt.Client:
    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
    except AttributeError:  # paho-mqtt 1.x
        client = mqtt.Client(client_id=client_id)

    def on_connect(c, userdata, flags, rc, properties=None):
        failed = rc.is_failure if hasattr(rc, "is_failure") else rc != 0
        print("[MQTT] Connected" if not failed else f"[MQTT] Connection failed: {rc}")

    client.on_connect = on_connect
    user, pw = os.getenv("MQTT_USERNAME"), os.getenv("MQTT_PASSWORD")
    if user and pw:
        client.username_pw_set(user, pw)
    if env_bool("MQTT_USE_TLS"):
        client.tls_set()  # system CA certificates, TLS 1.2+
    return client


def main():
    host = os.getenv("MQTT_HOST", "broker.hivemq.com")
    port = int(env_float("MQTT_PORT", 1883))
    topic = os.getenv("TELEMETRY_TOPIC", "ev/battery/telemetry")
    interval = env_float("SIM_INTERVAL_S", 1.0)

    print("=" * 70)
    print(" LAYER 1 - EDGE: 4-cell battery pack simulator")
    print("=" * 70)

    sim = BatteryPackSimulator()
    client = make_client(f"{os.getenv('MQTT_CLIENT_PREFIX', 'ev_digital_twin')}_sim_{int(time.time())}")

    try:
        client.connect(host, port, keepalive=60)
        client.loop_start()
        print(f"[MQTT] Publishing to {host}:{port}  topic='{topic}'")
    except Exception as e:
        print(f"[MQTT] Could not connect ({e}). Running in console-only mode.")

    step = 0
    try:
        while True:
            step += 1
            if step in SCHEDULE:
                sim.set_mode(SCHEDULE[step])
                if step == 185:
                    step = 0

            payload = sim.step()
            try:
                client.publish(topic, json.dumps(payload), qos=1)
            except Exception:
                pass

            t, dv, i = payload["pack_temp_c"], payload["delta_v_mv"], payload["pack_current_a"]
            icon = "RED " if t > 45 or dv > 100 or abs(i) > 180 else ("AMB " if t > 40 or dv > 50 else "GRN ")
            print(f"{icon}[{payload['timestamp'][11:19]}] {payload['mode']:<15} | "
                  f"{payload['pack_voltage_v']:6.2f}V | {i:+6.1f}A | {t:4.1f}C | "
                  f"dV {dv:5.1f}mV | SOC {payload['pack_soc_simulated'] * 100:5.1f}%")
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n[Simulator] Stopped.")
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()