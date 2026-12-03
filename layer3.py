#!/usr/bin/env python3
"""
LAYER 3 - DASHBOARD: Enterprise Streamlit HMI for the EV Battery Digital Twin
=============================================================================
Reads the SQLite database written by Layer 2 and shows:
1. Role-based login (Admin / Engineer) - usernames & passwords come from .env
2. Live KPI gauges: voltage, current, temperature, SOC (EKF), SOH
3. Dynamic alert center + simulated hardware interlocks (contactor, fan, buzzer, LED)
4. Rolling voltage curve, 4-cell thermal heatmap, incident log, safety recommendations
5. Auto-refresh (works now - the original checkbox never actually refreshed)

Run:   streamlit run layer3_dashboard.py
Reads: .env  (SQLITE_PATH, TABLE_NAME, ADMIN_*/ENGINEER_* credentials)
"""

import hmac
import json
import os
import sqlite3
import time
from pathlib import Path

from dotenv import load_dotenv
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Streamlit Page Configuration
st.set_page_config(
    page_title="Enterprise EV Battery Pack Digital Twin",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Enterprise CSS Styling
st.markdown("""
<style>
    .main { background-color: #0b0f19; }
    .alert-critical {
        background: linear-gradient(90deg, #7f1d1d 0%, #450a0a 100%);
        border-left: 6px solid #ef4444;
        color: #fef2f2;
        padding: 16px;
        border-radius: 8px;
        margin-bottom: 16px;
        animation: pulse 2s infinite;
    }
    .alert-warning {
        background: linear-gradient(90deg, #78350f 0%, #451a03 100%);
        border-left: 6px solid #f59e0b;
        color: #fffbeb;
        padding: 14px;
        border-radius: 8px;
        margin-bottom: 16px;
    }
    .alert-normal {
        background: linear-gradient(90deg, #064e3b 0%, #022c22 100%);
        border-left: 6px solid #10b981;
        color: #ecfdf5;
        padding: 12px 16px;
        border-radius: 8px;
        margin-bottom: 16px;
    }
    .recom-box {
        background: #1e1b4b;
        border: 1px solid #4338ca;
        border-radius: 8px;
        padding: 14px;
        color: #e0e7ff;
    }
</style>
""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")

DB_PATH = os.getenv("SQLITE_PATH", "battery_production.db")
if not os.path.isabs(DB_PATH):
    DB_PATH = str(BASE_DIR / DB_PATH)  # same file Layer 2 writes to, regardless of cwd
TABLE_NAME = os.getenv("TABLE_NAME", "battery_logs")

# ---------------- 1. ROLE-BASED AUTHENTICATION ----------------
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "user_role" not in st.session_state:
    st.session_state.user_role = None
if "username" not in st.session_state:
    st.session_state.username = None

# Logins come from .env (no passwords are hard-coded or displayed any more)
CREDENTIALS = {}
for _prefix, _role, _name in (("ADMIN", "Admin", "Principal Systems Architect"),
                              ("ENGINEER", "Engineer", "Lead Battery Test Engineer")):
    _user = os.getenv(f"{_prefix}_USERNAME", "").strip().lower()
    _pw = os.getenv(f"{_prefix}_PASSWORD", "")
    if _user and _pw:
        CREDENTIALS[_user] = {"password": _pw, "role": _role, "name": _name}

def login_form():
    st.markdown("<h2 style='text-align: center; color: #38bdf8;'>⚡ Enterprise EV Battery Digital Twin</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #94a3b8; font-size: 14px;'>Cyber-Physical BMS Telemetry, Predictive Analytics & Safety Interlocks</p>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1, 1.8, 1])
    with c2:
        with st.form("login_form"):
            st.subheader("🔐 Operator Sign-In")
            username_input = st.text_input("Username")
            password_input = st.text_input("Password", type="password", placeholder="••••••••")
            submit = st.form_submit_button("Authenticate Access", use_container_width=True)

            if submit:
                user = CREDENTIALS.get(username_input.strip().lower())
                if user and hmac.compare_digest(user["password"].encode(), password_input.encode()):
                    st.session_state.authenticated = True
                    st.session_state.user_role = user["role"]
                    st.session_state.username = user["name"]
                    st.success(f"Welcome, {user['name']} ({user['role']} session active)")
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

        if not CREDENTIALS:
            st.warning("No logins configured. Set ADMIN_USERNAME/ADMIN_PASSWORD (and/or ENGINEER_*) in .env, then restart.")

if not st.session_state.authenticated:
    login_form()
    st.stop()


# ---------------- 2. DATABASE INGESTION ----------------
def load_production_data(limit=100) -> pd.DataFrame:
    if not os.path.exists(DB_PATH):
        return pd.DataFrame()
    try:
        conn = sqlite3.connect(DB_PATH)
        query = f"SELECT * FROM {TABLE_NAME} ORDER BY id DESC LIMIT {int(limit)}"
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df
    except Exception as e:
        st.error(f"SQLite Read Error: {e}")
        return pd.DataFrame()

df = load_production_data(100)

if df.empty:
    latest = {
        "pack_voltage": 14.82,
        "pack_current": 46.5,
        "pack_temp": 31.8,
        "ambient_temp": 24.5,
        "hottest_cell_temp": 32.2,
        "hottest_cell_id": "CELL-03",
        "delta_v_mv": 14.8,
        "soc_coulomb": 0.884,
        "soc_ekf": 0.886,
        "soc_ci_lower": 0.881,
        "soc_ci_upper": 0.891,
        "soh_percent": 98.4,
        "rul_remaining_cycles": 2185,
        "interlock_status": "NORMAL",
        "interlock_tripped": 0,
        "hardware_interlocks": json.dumps({
            "contactor_relay_open": False,
            "cooling_fan_relay": "LOW_25%",
            "current_throttling": "UNRESTRICTED",
            "buzzer_active": False,
            "warning_led": "GREEN",
            "hvac_coolant_demand_pct": 25
        }),
        "warning_flags": json.dumps([]),
        "safety_recommendations": json.dumps(["Nominal 4-cell operations. Optimal liquid cooling parameters."]),
        "raw_cell_voltages": json.dumps([3.705, 3.712, 3.698, 3.705]),
        "raw_cell_temps": json.dumps([31.5, 31.8, 32.2, 31.7]),
        "mode": "CRUISING",
        "timestamp": "Live Simulation Baseline"
    }
    raw_cells = [3.705, 3.712, 3.698, 3.705]
    raw_temps = [31.5, 31.8, 32.2, 31.7]
else:
    df_chrono = df.iloc[::-1].reset_index(drop=True)
    latest = df.iloc[0].to_dict()
    try:
        raw_cells = json.loads(latest.get("raw_cell_voltages", "[]"))
        if not raw_cells or len(raw_cells) < 4:
            raw_cells = [latest["pack_voltage"] / 4.0] * 4
    except Exception:
        raw_cells = [latest["pack_voltage"] / 4.0] * 4

    try:
        raw_temps = json.loads(latest.get("raw_cell_temps", "[]"))
        if not raw_temps or len(raw_temps) < 4:
            raw_temps = [latest["pack_temp"]] * 4
    except Exception:
        raw_temps = [latest["pack_temp"]] * 4


# ---------------- SIDEBAR: CONTROLS & RBAC ----------------
with st.sidebar:
    st.markdown(f"**Operator:** `{st.session_state.username}`")
    st.markdown(f"**Portal:** `[{st.session_state.user_role} Access]`")
    if st.button("🚪 Sign Out", use_container_width=True):
        st.session_state.authenticated = False
        st.session_state.user_role = None
        st.rerun()

    st.markdown("---")
    st.subheader("⚙️ Twin Pipeline Controls")
    auto_refresh = st.checkbox("Auto-Refresh Telemetry", value=True)
    refresh_sec = st.slider("Polling Frequency (s)", min_value=1, max_value=10, value=2)

    # Admin Exclusive Controls
    if st.session_state.user_role == "Admin":
        st.markdown("---")
        st.subheader("🛡️ Admin Safety Override")
        override_contactor = st.toggle("Force Contactor Manual Override", value=False)
        if override_contactor:
            st.warning("⚠️ Contactor override active. Safety shutdown suppressed.")
        st.number_input("Thermal Cutoff Threshold (°C)", value=45.0, step=1.0)
        st.number_input("Imbalance Cutoff Threshold (mV)", value=100.0, step=5.0)

    st.markdown("---")
    st.markdown("""
    **Active 3-Layer Architecture:**
    - L1: Edge - 4-cell pack simulator -> MQTT
    - L2: Analytics - EKF, SOH, RUL, interlocks -> SQLite
    - L3: Dashboard - this Streamlit HMI
    """)


# Helper function to render gauge
def render_gauge(title, value, min_val, max_val, unit, warning_thresh=None, crit_thresh=None, is_higher_bad=True):
    bar_color = "#38bdf8"
    if crit_thresh is not None:
        if (is_higher_bad and value >= crit_thresh) or (not is_higher_bad and value <= crit_thresh):
            bar_color = "#ef4444"
        elif warning_thresh is not None:
            if (is_higher_bad and value >= warning_thresh) or (not is_higher_bad and value <= warning_thresh):
                bar_color = "#f59e0b"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 13, 'color': '#94a3b8'}},
        number={'suffix': f" {unit}", 'font': {'size': 20, 'color': '#ffffff'}},
        gauge={
            'axis': {'range': [min_val, max_val], 'tickcolor': '#64748b'},
            'bar': {'color': bar_color, 'thickness': 0.28},
            'bgcolor': "rgba(30, 41, 59, 0.6)",
            'borderwidth': 1,
            'bordercolor': "#334155"
        }
    ))
    fig.update_layout(
        height=170,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        font={'color': "#f8fafc"}
    )
    return fig


# ---------------- HEADER & DYNAMIC ALERT CENTER ----------------
st.title("⚡ Enterprise EV Battery Digital Twin Station")
st.caption(f"Portal: **{st.session_state.user_role} View** | Pack ID: `EV-BAT-4S-MODULE-01` | Database: `{Path(DB_PATH).name}`")

# Parse Hardware Interlock States & Flags
interlock_status = latest.get("interlock_status", "NORMAL")
is_tripped = bool(latest.get("interlock_tripped", 0))

try:
    hw_states = json.loads(latest.get("hardware_interlocks", "{}")) if isinstance(latest.get("hardware_interlocks"), str) else latest.get("hardware_interlocks", {})
except Exception:
    hw_states = {"contactor_relay_open": False, "cooling_fan_relay": "OFF", "current_throttling": "UNRESTRICTED", "buzzer_active": False, "warning_led": "GREEN"}

try:
    flags = json.loads(latest.get("warning_flags", "[]")) if isinstance(latest.get("warning_flags"), str) else latest.get("warning_flags", [])
except Exception:
    flags = []

try:
    recoms = json.loads(latest.get("safety_recommendations", "[]")) if isinstance(latest.get("safety_recommendations"), str) else latest.get("safety_recommendations", [])
except Exception:
    recoms = ["Standard operations nominal."]

# 🚨 DYNAMIC ALERT CENTER PANEL
st.markdown("### 🚨 Dynamic Alert Center & Safety Interlock Panel")

if interlock_status == "CRITICAL" or is_tripped:
    st.markdown(f"""
    <div class="alert-critical">
        <h3 style="margin: 0 0 6px 0;">🚨 CRITICAL SAFETY INTERLOCK TRIPPED — HIGH VOLTAGE CONTACTOR OPEN</h3>
        <p style="margin: 0; font-size: 13px;">Critical thermal or electrical threshold violated. Physical safety interlocks automatically engaged.</p>
        <ul style="margin: 8px 0 0 20px; font-size: 13px;">
            {''.join(f'<li><strong>{f}</strong></li>' for f in flags)}
        </ul>
    </div>
    """, unsafe_allow_html=True)
elif interlock_status == "WARNING":
    st.markdown(f"""
    <div class="alert-warning">
        <h3 style="margin: 0 0 6px 0;">⚠️ THERMAL / ELECTRICAL ANOMALY ADVISORY ACTIVE</h3>
        <p style="margin: 0; font-size: 13px;">BMS operating outside optimal bounds. Automated liquid cooling and current throttling engaged.</p>
        <ul style="margin: 8px 0 0 20px; font-size: 13px;">
            {''.join(f'<li>{f}</li>' for f in flags)}
        </ul>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="alert-normal">
        <strong>🟢 SYSTEM NOMINAL:</strong> 4-cell module balanced within nominal parameters (ΔV &lt; 50mV). Contactors closed, fan relay nominal.
    </div>
    """, unsafe_allow_html=True)

# Hardware Response Metrics
h1, h2, h3, h4, h5 = st.columns(5)

with h1:
    relay_open = hw_states.get("contactor_relay_open", False)
    st.metric("HV Contactor Relay", "OPEN (TRIPPED)" if relay_open else "CLOSED (SAFE)", delta="Power Cutoff" if relay_open else "Engaged", delta_color="inverse")

with h2:
    fan_state = hw_states.get("cooling_fan_relay", "OFF")
    st.metric("Cooling Fan Relay", fan_state, delta="Max Flow" if "MAX" in fan_state else "Normal")

with h3:
    throttle_state = hw_states.get("current_throttling", "UNRESTRICTED")
    st.metric("Current Throttling", throttle_state, delta="Derated" if throttle_state != "UNRESTRICTED" else "Full Power", delta_color="inverse")

with h4:
    buzzer_on = hw_states.get("buzzer_active", False)
    st.metric("Acoustic Buzzer", "AUDIBLE ALARM" if buzzer_on else "STANDBY / QUIET", delta="Active" if buzzer_on else "Quiet", delta_color="inverse")

with h5:
    led_color = hw_states.get("warning_led", "GREEN")
    st.metric("Warning LED Flag", f"STATUS: {led_color}", delta="Flashing" if led_color != "GREEN" else "Steady")


# ---------------- 3. LIVE KPI GAUGES ----------------
st.markdown("---")
st.subheader("📊 Live Telemetry KPI Gauges")
g1, g2, g3, g4, g5 = st.columns(5)

v_pack = round(latest["pack_voltage"], 2)
i_pack = round(latest["pack_current"], 1)
t_pack = round(latest["pack_temp"], 1)
soc_pct = round(latest["soc_ekf"] * 100.0, 1)
soh_pct = round(latest["soh_percent"], 1)

with g1:
    st.plotly_chart(render_gauge("Pack Voltage", v_pack, 11.0, 17.5, "V", 16.8, 17.0), use_container_width=True)
with g2:
    st.plotly_chart(render_gauge("Pack Current", i_pack, -80.0, 200.0, "A", 160.0, 190.0), use_container_width=True)
with g3:
    st.plotly_chart(render_gauge("Pack Temp", t_pack, 15.0, 65.0, "°C", 40.0, 45.0), use_container_width=True)
with g4:
    st.plotly_chart(render_gauge("SOC (EKF)", soc_pct, 0.0, 100.0, "%", 20.0, 10.0, is_higher_bad=False), use_container_width=True)
with g5:
    st.plotly_chart(render_gauge("State of Health", soh_pct, 60.0, 100.0, "%", 80.0, 70.0, is_higher_bad=False), use_container_width=True)


# ---------------- 4. INTERACTIVE VISUALIZATIONS ----------------
st.markdown("---")
col_chart_left, col_chart_right = st.columns([1.1, 0.9])

with col_chart_left:
    st.subheader("📈 Rolling Voltage Curves & Relaxation")
    if not df.empty and len(df) > 1:
        rev_df = df.iloc[::-1].reset_index(drop=True)
        fig_curves = go.Figure()
        fig_curves.add_trace(go.Scatter(y=rev_df["pack_voltage"], mode='lines', name='Pack Voltage (V)', line=dict(color='#38bdf8', width=2.5)))
        fig_curves.update_layout(
            height=280,
            margin=dict(l=10, r=10, t=20, b=10),
            yaxis_title="Voltage (V)",
            xaxis_title="Recent Telemetry Frames",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(15, 23, 42, 0.6)',
            font=dict(color='#cbd5e1')
        )
        st.plotly_chart(fig_curves, use_container_width=True)
    else:
        st.info("Gathering rolling telemetry points...")

with col_chart_right:
    st.subheader("🌡️ 4-Cell Thermal Heatmap")
    heatmap_z = [[raw_temps[0], raw_temps[1]], [raw_temps[2], raw_temps[3]]]
    fig_heat = go.Figure(data=go.Heatmap(
        z=heatmap_z,
        x=["Col A", "Col B"],
        y=["Row 1", "Row 2"],
        colorscale='Hot',
        reversescale=True,
        text=[[f"{raw_temps[0]}°C (C1)", f"{raw_temps[1]}°C (C2)"], [f"{raw_temps[2]}°C (C3)", f"{raw_temps[3]}°C (C4)"]],
        texttemplate="%{text}",
        textfont={"size": 13, "color": "white"}
    ))
    fig_heat.update_layout(
        height=280,
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#cbd5e1')
    )
    st.plotly_chart(fig_heat, use_container_width=True)


# ---------------- 5. INCIDENT LOG HISTORY TABLE ----------------
st.markdown("---")
st.subheader("📋 Active Safety Interlock Incident Log History")

# Query recent incidents or warnings from database
if not df.empty:
    incidents_df = df[df["interlock_status"].isin(["WARNING", "CRITICAL"])][
        ["id", "timestamp", "interlock_status", "pack_temp", "delta_v_mv", "pack_current", "mode", "warning_flags"]
    ].copy()
    if not incidents_df.empty:
        st.dataframe(incidents_df.head(15), use_container_width=True)
    else:
        st.success("No active or historical safety violations in current session buffer.")
else:
    st.write("Awaiting incoming telemetry...")


# ---------------- 6. AUTOMATED SAFETY RECOMMENDATION PANEL ----------------
st.subheader("🤖 Automated Engineering Safety Recommendation Engine")
st.markdown(f"""
<div class="recom-box">
    <h4 style="margin: 0 0 8px 0; color: #a5b4fc;">AI Diagnostics Advisory (Layer 2 Supervisor)</h4>
    <ul style="margin: 0 0 0 20px;">
        {''.join(f'<li>{r}</li>' for r in recoms)}
    </ul>
</div>
""", unsafe_allow_html=True)


# ---------------- 7. SQLITE LOGS TABLE WITH CSV EXPORT ----------------
with st.expander("🔍 Inspect Full SQLite Database"):
    if not df.empty:
        st.dataframe(df.head(25), use_container_width=True)
        csv_data = df.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Export SQLite Telemetry to CSV", data=csv_data, file_name="ev_battery_production_logs.csv", mime="text/csv")
    else:
        st.write("Awaiting incoming records from `layer2_analytics_engine.py`...")


# ---------------- 8. AUTO-REFRESH ----------------
if auto_refresh:
    time.sleep(refresh_sec)
    st.rerun()