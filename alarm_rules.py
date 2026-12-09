"""Batch alarm rules for time-ordered motor current measurements."""

import pandas as pd


def high_current_runs(series, max_gap, threshold=5.0):
    """Return start, end and elapsed duration of high-current runs."""
    high = series.ge(threshold)
    gaps = series.index.to_series().diff()
    starts_new_run = high.ne(high.shift()) | gaps.gt(max_gap)

    runs = (
        series[high]
        .groupby(starts_new_run.cumsum()[high])
        .agg(start=lambda values: values.index[0],
             end=lambda values: values.index[-1])
    )
    runs["duration"] = runs["end"] - runs["start"]
    return runs


def current_alarms(current, duration_limit, max_gap, threshold=5.0):
    """Return one candidate alarm per qualifying high-current run."""
    test_runs = high_current_runs(current, max_gap, threshold)
    alerts = test_runs.loc[test_runs["duration"] >= duration_limit].copy()
    alerts["alarm_time"] = alerts["start"] + duration_limit
    return alerts


def recovery_times(current, recovery_duration, max_gap, threshold=5.0):
    """Return the first qualifying low-current sample in each recovery run."""
    gaps = current.index.to_series().diff()
    low_current = current.lt(threshold)
    new_run = low_current.ne(low_current.shift()) | gaps.gt(max_gap)

    times = []

    for _, readings in current[low_current].groupby(new_run.cumsum()[low_current]):
        recovery_at = readings.index[0] + recovery_duration
        position = readings.index.searchsorted(recovery_at)
        if position < len(readings):
            times.append(readings.index[position])

    return pd.DatetimeIndex(times, tz=current.index.tz)


def filter_repeated_alarms(current, alerts, recovery_duration, max_gap, threshold=5.0):
    """Suppress new alerts until a sustained low-current recovery is observed."""
    recoveries = recovery_times(current, recovery_duration, max_gap, threshold)
    kept = []

    # Her doğrulanmış toparlanmadan sonra ilk alarmı bildir.
    last_recovery_count = -1

    for alarm in alerts.sort_values("alarm_time").itertuples():
        recovery_count = recoveries.searchsorted(alarm.alarm_time, side="right")
        if recovery_count > last_recovery_count:
            kept.append(alarm.Index)
            last_recovery_count = recovery_count
    return alerts.loc[kept]
