"""Streamlit dashboard for the MetroPT-3 alarm demonstration."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from alarm_rules import current_alarms, filter_repeated_alarms, high_current_runs

DATA_DIR = Path(__file__).resolve().parent / "data" / "raw"
EVENT_START = pd.Timestamp("2020-06-05 10:00")
CURRENT_LIMIT = 5.0
RECOVERY_DURATION = pd.Timedelta(minutes=2)


@st.cache_data
def analyze_csv(path: Path, modified_at: int):
    data = pd.read_csv(path, usecols=["timestamp", "Motor_current"],
                       parse_dates=["timestamp"])
    current = data.dropna().set_index("timestamp")["Motor_current"].sort_index(
        kind="stable"
    )
    current = current[~current.index.duplicated()]

    max_gap = 3 * current.index.to_series().diff().median()
    reference_end = current.index.min() + pd.Timedelta(days=30)
    reference_runs = high_current_runs(
        current.loc[current.index < reference_end], max_gap, CURRENT_LIMIT
    )
    duration_limit = max(
        pd.Timedelta(minutes=5), reference_runs["duration"].quantile(0.99).ceil("min")
    )
    evaluation = current.loc[current.index >= reference_end]
    candidates = current_alarms(evaluation, duration_limit, max_gap, CURRENT_LIMIT)
    alerts = filter_repeated_alarms(
        evaluation, candidates, RECOVERY_DURATION, max_gap, CURRENT_LIMIT
    )
    early = alerts["alarm_time"].between(
        EVENT_START - pd.Timedelta(hours=2), EVENT_START, inclusive="left"
    )
    return current.loc[
        EVENT_START - pd.Timedelta(hours=2):EVENT_START + pd.Timedelta(minutes=30)
    ], alerts.loc[early, "alarm_time"].min(), len(alerts)


st.set_page_config(page_title="Factory Pulse Vision", layout="wide")
st.title("Factory Pulse Vision")
st.caption("MetroPT-3 · Geçmiş sensör kaydı · Hava kaçağı 3 · 5 Haziran 2020")

files = sorted(DATA_DIR.rglob("*.csv"))
if len(files) != 1:
    st.error("data/raw klasöründe ayıklanmış tek bir MetroPT-3 CSV dosyası olmalı.")
    st.stop()

try:
    current, alarm_time, alarm_count = analyze_csv(files[0], files[0].stat().st_mtime_ns)
except (OSError, ValueError) as error:
    st.error(f"CSV okunamadı veya değerlendirilemedi. {error}")
    st.stop()
if current.empty:
    st.error("Üçüncü olayın çevresinde motor akımı ölçümü bulunamadı.")
    st.stop()

has_alarm = pd.notna(alarm_time)
lead = "—"
if has_alarm:
    minutes, seconds = divmod(int((EVENT_START - alarm_time).total_seconds()), 60)
    lead = f"{minutes} dk {seconds} sn"

alarm_card, event_card, lead_card = st.columns(3)
alarm_card.metric("İlk erken alarm", alarm_time.strftime("%H:%M:%S") if has_alarm else "Yok")
event_card.metric("Raporlanan başlangıç", EVENT_START.strftime("%H:%M:%S"))
lead_card.metric("Erken uyarı süresi", lead)

lookback = st.slider("Olaydan önce gösterilen süre (dakika)", 10, 120, 30, step=5)
left = EVENT_START - pd.Timedelta(minutes=lookback)
right = EVENT_START + pd.Timedelta(minutes=30)
visible = current.loc[left:right]

fig, ax = plt.subplots(figsize=(12, 3.4), layout="constrained")
ax.plot(visible.index, visible, color="#147d80", linewidth=1.2, label="Motor akımı")
ax.axhline(CURRENT_LIMIT, color="#6b7280", linestyle=":", label="5 A eşiği")
if has_alarm and alarm_time >= left:
    ax.axvline(alarm_time, color="#c66a09", label="Alarm")
ax.axvline(EVENT_START, color="#ba3648", linestyle="--", label="Raporlanan başlangıç")
ax.set(xlim=(left, right), xlabel="Kayıt saati", ylabel="Motor akımı (A)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax.grid(axis="y", alpha=0.2)
ax.legend(loc="lower right")
st.pyplot(fig)
plt.close(fig)
st.caption(f"Değerlendirme döneminin tamamında {alarm_count} alarm üretildi.")
