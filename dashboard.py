"""Streamlit dashboard for the MetroPT-3 alarm demonstration."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from alarm_rules import (
    current_alarms,
    filter_repeated_alarms,
    high_current_runs,
    recovery_times,
)

DATA_DIR = Path(__file__).resolve().parent / "data" / "raw"
EVENT_STARTS = {
    1: pd.Timestamp("2020-04-18 00:00"),
    2: pd.Timestamp("2020-05-29 23:30"),
    3: pd.Timestamp("2020-06-05 10:00"),
    4: pd.Timestamp("2020-07-15 14:30"),
}
EARLY_WINDOW = pd.Timedelta(hours=2)
AFTER_WINDOW = pd.Timedelta(minutes=30)
CURRENT_LIMIT = 5.0
IDLE_CURRENT_LIMIT = 1.0
RECOVERY_DURATION = pd.Timedelta(minutes=2)


@st.cache_data
def analyze_csv(path: Path, modified_at: int):
    data = pd.read_csv(path, usecols=["timestamp", "Motor_current", "TP2", "Oil_temperature"],
                       parse_dates=["timestamp"])
    signals = data.dropna(subset=["timestamp"]).set_index("timestamp").sort_index(
        kind="stable"
    )
    context = signals[["TP2", "Oil_temperature"]]
    context = context[~context.index.duplicated()]
    current = signals["Motor_current"].dropna()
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
    alarm_times = alerts["alarm_time"]
    recoveries = recovery_times(evaluation, RECOVERY_DURATION, max_gap, CURRENT_LIMIT)
    event_data = {}
    for number, start in EVENT_STARTS.items():
        left, right = start - EARLY_WINDOW, start + AFTER_WINDOW
        window = current.loc[left:right]
        timeline = []
        for run in alerts.loc[alarm_times.between(left, right)].itertuples():
            alarm = run.alarm_time
            following = recoveries[recoveries.searchsorted(alarm, side="right"):]
            recovery = following[0] if len(following) and following[0] <= right else pd.NaT
            timeline.append((run.start, alarm, recovery))
        event_data[number] = (window, context.loc[left:right], timeline)
    return event_data, len(alerts), max_gap


st.set_page_config(page_title="Factory Pulse Vision", layout="wide")
st.title("Factory Pulse Vision")
st.caption("MetroPT-3 · Geçmiş sensör kayıtları")
event_number = st.selectbox(
    "Hava kaçağı olayı",
    options=list(EVENT_STARTS),
    index=2,
    format_func=lambda number: f"Olay {number} · {EVENT_STARTS[number]:%d.%m.%Y %H:%M}",
)
event_start = EVENT_STARTS[event_number]

files = sorted(DATA_DIR.rglob("*.csv"))
if len(files) != 1:
    st.error("data/raw klasöründe ayıklanmış tek bir MetroPT-3 CSV dosyası olmalı.")
    st.stop()

try:
    event_data, alarm_count, max_gap = analyze_csv(files[0], files[0].stat().st_mtime_ns)
except (OSError, ValueError) as error:
    st.error(f"CSV okunamadı veya değerlendirilemedi. {error}")
    st.stop()
current, context, timeline = event_data[event_number]
if current.empty:
    st.error("Seçilen olayın çevresinde motor akımı ölçümü bulunamadı.")
    st.stop()

early_alarms = [entry for entry in timeline if entry[1] < event_start]
alarm_time = early_alarms[0][1] if early_alarms else pd.NaT
has_alarm = bool(early_alarms)
lead = "—"
if has_alarm:
    minutes, seconds = divmod(int((event_start - alarm_time).total_seconds()), 60)
    lead = f"{minutes} dk {seconds} sn"

alarm_card, event_card, lead_card = st.columns(3)
alarm_card.metric("İlk erken alarm", alarm_time.strftime("%H:%M:%S") if has_alarm else "2 saat içinde yok")
event_card.metric("Raporlanan başlangıç", event_start.strftime("%H:%M:%S"))
lead_card.metric("Erken uyarı süresi", lead)

st.subheader("Raporlanan başlangıçtan hemen önce")
prior_current = current.loc[current.index < event_start]
if prior_current.empty or event_start - prior_current.index[-1] > max_gap:
    st.info("Başlangıca yeterince yakın akım ölçümü yok. Çalışma durumu bilinmiyor.")
else:
    last_timestamp = prior_current.index[-1]
    last_current = prior_current.iloc[-1]
    if last_current < IDLE_CURRENT_LIMIT:
        state = "Akım sıfıra yakın"
        explanation = "Yüksek akım koşulu sağlanmıyor. Motor duruyor olabilir."
    elif last_current < CURRENT_LIMIT:
        state = "Akım alarm eşiğinin altında"
        explanation = "Yüksek akım koşulu sağlanmıyor."
    else:
        state = "Akım alarm eşiğinde veya üzerinde"
        active = any(
            pd.isna(recovery) or recovery >= event_start for _, _, recovery in early_alarms
        )
        explanation = (
            "Daha önce bildirim geldi. Başlangıçtan önce toparlanma gözlenmedi."
            if active
            else "Bu ölçüm yüksek. Bildirim için süre ve toparlanma koşulları da kontrol edilir."
        )
    st.markdown(f"**{state} · {last_current:.2f} A · {last_timestamp:%H:%M:%S}**")
    st.caption(explanation)
    st.caption("1 A altı, bu veri setinde sıfıra yakın akımı göstermek için seçilen bir sınırdır.")


lookback = st.slider("Olaydan önce gösterilen süre (dakika)", 10, 120, 30, step=5)
left = event_start - pd.Timedelta(minutes=lookback)
right = event_start + AFTER_WINDOW
visible = current.loc[left:right]

def break_at_gaps(series, max_gap):
    """Insert a missing point between measurements separated by a long gap."""
    gaps = series.index.to_series().diff()
    gaps = gaps[gaps.gt(max_gap)]
    markers = gaps.index - gaps.array / 2
    return pd.concat([series, pd.Series(float("nan"), index=markers)]).sort_index()


sample_gaps = visible.index.to_series().diff()
sample_gaps = sample_gaps[sample_gaps.gt(max_gap)]
visible = break_at_gaps(visible, max_gap)

fig, (current_ax, pressure_ax, temperature_ax) = plt.subplots(
    3, 1, figsize=(12, 8), sharex=True, layout="constrained"
)
current_ax.plot(visible.index, visible, color="#147d80", linewidth=1.2)
current_ax.axhline(CURRENT_LIMIT, color="#6b7280", linestyle=":", label="5 A eşiği")
visible_context = context.loc[left:right]
pressure = break_at_gaps(visible_context["TP2"], max_gap)
temperature = break_at_gaps(visible_context["Oil_temperature"], max_gap)
pressure_ax.plot(
    pressure.index, pressure, color="#4758a6", linewidth=1.2
)
current_ax.set_ylabel("Motor akımı (A)")
pressure_ax.set_ylabel("TP2 basıncı (bar)")
temperature_ax.plot(
    temperature.index, temperature,
    color="#963e5b", linewidth=1.2,
)
temperature_ax.set_ylabel("Yağ sıcaklığı (°C)")
temperature_ax.set_xlabel("Kayıt saati")
temperature_ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %H:%M"))

markers = [
    (0, "#6945a1", "-.", "İlk yüksek akım ölçümü"),
    (1, "#c66a09", "-", "Alarm"),
    (2, "#22804b", "-.", "Toparlanma"),
]
for ax in (current_ax, pressure_ax, temperature_ax):
    for index, (gap_end, gap_duration) in enumerate(sample_gaps.items()):
        ax.axvspan(
            gap_end - gap_duration, gap_end, color="#94a3b8", alpha=0.23,
            linewidth=0, label="Ölçüm boşluğu" if index == 0 else None,
        )
    for column, color, style, label in markers:
        times = [entry[column] for entry in timeline if pd.notna(entry[column])
                 and left <= entry[column] <= right]
        for index, timestamp in enumerate(times):
            ax.axvline(timestamp, color=color, linestyle=style,
                       label=label if index == 0 else None)
    ax.axvline(event_start, color="#ba3648", linestyle="--", label="Raporlanan başlangıç")
    ax.set_xlim(left, right)
    ax.grid(axis="y", alpha=0.2)

current_ax.legend(
    loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False
)
st.pyplot(fig)
plt.close(fig)
if not sample_gaps.empty:
    longest_gap = sample_gaps.max()
    gap_end = sample_gaps.idxmax()
    gap_start = gap_end - longest_gap
    minutes, seconds = divmod(int(longest_gap.total_seconds()), 60)
    st.caption(
        f"En uzun ölçüm boşluğu · {gap_start:%H:%M:%S}–{gap_end:%H:%M:%S} "
        f"· {minutes} dk {seconds} sn"
    )
if has_alarm and alarm_time < left:
    st.caption("İlk alarmı grafikte görmek için olay öncesi süreyi artır.")
st.caption(f"Değerlendirme döneminin tamamında {alarm_count} alarm üretildi.")

st.subheader("Başlangıçtan önceki bildirimler")
if early_alarms:
    rows = []
    for high_start, alarm, recovery in early_alarms:
        recovered_before_event = pd.notna(recovery) and recovery <= event_start
        rows.append({
            "Yüksek akım başlangıcı": high_start.strftime("%d.%m %H:%M:%S"),
            "Alarm": alarm.strftime("%d.%m %H:%M:%S"),
            "Başlangıca kalan (dk)": round((event_start - alarm).total_seconds() / 60, 2),
            "Başlangıçtan önce toparlanma": (
                recovery.strftime("%d.%m %H:%M:%S") if recovered_before_event else "Gözlenmedi"
            ),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Toparlanma, akımın en az 2 dakika boyunca 5 A altında ölçülmesidir.")
else:
    st.caption("Raporlanan başlangıçtan önceki iki saatte bildirim yok.")
