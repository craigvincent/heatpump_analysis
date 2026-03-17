"""
utils.py — Shared helper functions for heat pump data analysis.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATA_PATH = "Raw_Data_V1.csv"

CUMULATIVE_ENERGY_COLS = [
    "Heat_Pump_Energy_Consumed",
    "Heat_Pump_Energy_Output",
    "Whole_System_Energy_Consumed",
    "Circulation_Pump_Energy_Consumed",
    "Immersion_Heater_Energy_Consumed",
]

INSTANTANEOUS_COLS = [
    "Instantaneous Heat_Pump_Energy_Consumed",
    "Instantaneous Immersion_Heater_Energy_Consumed",
    "Instantaneous Whole_System_Energy_Consumed",
    "Instantaneous Heat_Pump_Energy_Output",
    "Instantaneous Circulation_Pump_Energy_Consumed",
    "Cleaned Instantaneous Heat_Pump_Energy_Output",
]

TEMPERATURE_COLS = [
    "External_Air_Temperature",
    "Internal_Air_Temperature",
    "Heat_Pump_Heating_Flow_Temperature",
    "Heat_Pump_Return_Temperature",
]

PROPERTY_META_COLS = [
    "Property_ID", "Postcode", "House_Form", "House_Age",
    "HP_Brand", "HP_Model", "HP_Size_kW", "HP_Refrigerant",
]

# Consistent colour palette for categorical breakdowns
CATEGORY_COLOURS = px.colors.qualitative.Safe


# ---------------------------------------------------------------------------
# House_Age normalisation
# ---------------------------------------------------------------------------

def _normalise_age_band(raw: str) -> str:
    """Collapse inconsistent House_Age strings to a canonical band."""
    mappings = {
        "Pre 1919":    "Pre-1919",
        "1900 - 1929": "Pre-1919",
        "1919-1944":   "1919-1944",
        "1945-1964":   "1945-1964",
        "1950 - 1966": "1945-1964",
        "1965-1980":   "1965-1980",
        "1967 - 1975": "1965-1980",
        "1976 - 1982": "1976-1982",
        "1981-1990":   "1981-1990",
        "1983 - 1990": "1981-1990",
        "1991-2000":   "1991-2000",
        "2001+":       "2001+",
    }
    return mappings.get(str(raw).strip(), str(raw).strip())


AGE_BAND_ORDER = [
    "Pre-1919", "1919-1944", "1945-1964", "1965-1980",
    "1976-1982", "1981-1990", "1991-2000", "2001+",
]


# ---------------------------------------------------------------------------
# Load & clean
# ---------------------------------------------------------------------------

def load_and_clean(path: str = DATA_PATH) -> pd.DataFrame:
    """
    Load Raw_Data_V1.csv, parse timestamps, normalise categories,
    compute COP and delta energy columns.

    Returns a cleaned DataFrame sorted by Property_ID, Timestamp.
    """
    df = pd.read_csv(path, parse_dates=["Timestamp"], dayfirst=True)

    # Normalise House_Age
    df["House_Age"] = df["House_Age"].apply(_normalise_age_band)
    df["House_Age"] = pd.Categorical(df["House_Age"], categories=AGE_BAND_ORDER, ordered=True)

    # HP_Size_kW as numeric
    df["HP_Size_kW"] = pd.to_numeric(df["HP_Size_kW"], errors="coerce")

    # Sort so per-property diffs are meaningful
    df = df.sort_values(["Property_ID", "Timestamp"]).reset_index(drop=True)

    # --- Delta energy from cumulative totals ---
    # Per-property diff; first row of each property → NaN (expected)
    for col in CUMULATIVE_ENERGY_COLS:
        delta_col = f"Delta_{col}"
        df[delta_col] = (
            df.groupby("Property_ID")[col]
            .diff()
            .where(df.groupby("Property_ID")["Property_ID"].transform("cumcount") > 0)
        )
        # Clamp negatives (meter resets / data artefacts) to NaN
        df.loc[df[delta_col] < 0, delta_col] = np.nan

    # --- COP from delta columns ---
    with np.errstate(divide="ignore", invalid="ignore"):
        df["COP_Delta"] = np.where(
            df["Delta_Heat_Pump_Energy_Consumed"] > 0,
            df["Delta_Heat_Pump_Energy_Output"] / df["Delta_Heat_Pump_Energy_Consumed"],
            np.nan,
        )
        # Cleaned instantaneous COP
        df["COP_Instantaneous"] = np.where(
            df["Instantaneous Heat_Pump_Energy_Consumed"] > 0,
            df["Cleaned Instantaneous Heat_Pump_Energy_Output"]
            / df["Instantaneous Heat_Pump_Energy_Consumed"],
            np.nan,
        )

    # Cap implausible COP values (> 10 or < 0)
    for cop_col in ["COP_Delta", "COP_Instantaneous"]:
        df.loc[(df[cop_col] < 0) | (df[cop_col] > 10), cop_col] = np.nan

    # --- Whole-system power in kW (energy per 2-min interval → kW) ---
    # Delta is in kWh per 2-min interval; divide by interval hours to get kW
    INTERVAL_HOURS = 2 / 60
    df["Whole_System_Power_kW"] = df["Delta_Whole_System_Energy_Consumed"] / INTERVAL_HOURS
    # Cap implausible spikes (meter resets produce anomalous large deltas)
    # Largest HP in dataset is 16 kW; whole system (HP + immersion + circ pump)
    # should not exceed ~30 kW for any domestic property
    df.loc[df["Whole_System_Power_kW"] > 30, "Whole_System_Power_kW"] = np.nan

    # Convenience time columns
    df["Date"] = df["Timestamp"].dt.date
    df["Hour"] = df["Timestamp"].dt.hour
    df["DayOfWeek"] = df["Timestamp"].dt.day_name()

    return df


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def aggregate_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a per-property, per-hour aggregated DataFrame.
    Energy sums, temperature means, COP means.
    """
    delta_cols  = [f"Delta_{c}" for c in CUMULATIVE_ENERGY_COLS]
    inst_cols   = INSTANTANEOUS_COLS
    temp_cols   = TEMPERATURE_COLS
    cop_cols    = ["COP_Delta", "COP_Instantaneous"]
    meta_cols   = ["House_Form", "House_Age", "HP_Brand", "HP_Size_kW", "HP_Model"]

    hourly = (
        df.groupby(["Property_ID"] + meta_cols + [pd.Grouper(key="Timestamp", freq="h")])
        .agg(
            **{c: (c, "sum") for c in delta_cols},
            **{c: (c, "sum") for c in inst_cols},
            **{c: (c, "mean") for c in temp_cols},
            **{c: (c, "mean") for c in cop_cols},
        )
        .reset_index()
    )
    hourly["Date"] = hourly["Timestamp"].dt.date
    hourly["Hour"] = hourly["Timestamp"].dt.hour
    return hourly


def aggregate_daily(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a per-property, per-day aggregated DataFrame.
    """
    delta_cols  = [f"Delta_{c}" for c in CUMULATIVE_ENERGY_COLS]
    inst_cols   = INSTANTANEOUS_COLS
    temp_cols   = TEMPERATURE_COLS
    cop_cols    = ["COP_Delta", "COP_Instantaneous"]
    meta_cols   = ["House_Form", "House_Age", "HP_Brand", "HP_Size_kW", "HP_Model"]

    daily = (
        df.groupby(["Property_ID"] + meta_cols + [pd.Grouper(key="Timestamp", freq="D")])
        .agg(
            **{c: (c, "sum") for c in delta_cols},
            **{c: (c, "sum") for c in inst_cols},
            **{c: (c, "mean") for c in temp_cols},
            **{c: (c, "mean") for c in cop_cols},
        )
        .reset_index()
    )
    daily["Date"] = daily["Timestamp"].dt.date
    return daily


def aggregate_fine(df: pd.DataFrame, freq: str = "15min") -> pd.DataFrame:
    """
    Aggregate at sub-hourly resolution (default 15-min) for peak demand analysis.
    Sums energy deltas, averages temperatures and COP, and carries peak power.

    Parameters
    ----------
    freq : pandas offset alias — e.g. '2min' (raw), '15min', '30min', '1h'
    """
    meta_cols = ["House_Form", "House_Age", "HP_Brand", "HP_Size_kW"]
    return (
        df.groupby(["Property_ID"] + meta_cols + [pd.Grouper(key="Timestamp", freq=freq)])
        .agg(
            Delta_Whole_System_Energy_Consumed=("Delta_Whole_System_Energy_Consumed", "sum"),
            Delta_Heat_Pump_Energy_Consumed=("Delta_Heat_Pump_Energy_Consumed", "sum"),
            Delta_Heat_Pump_Energy_Output=("Delta_Heat_Pump_Energy_Output", "sum"),
            Peak_System_Power_kW=("Whole_System_Power_kW", "max"),
            Mean_System_Power_kW=("Whole_System_Power_kW", "mean"),
            COP_Delta=("COP_Delta", "mean"),
            External_Air_Temperature=("External_Air_Temperature", "mean"),
            Internal_Air_Temperature=("Internal_Air_Temperature", "mean"),
            Heat_Pump_Heating_Flow_Temperature=("Heat_Pump_Heating_Flow_Temperature", "mean"),
        )
        .reset_index()
    )


def daily_peak_demand(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-property, per-day peak demand statistics.
    Shows how maximum demand varies across the monitoring period.

    Columns
    -------
    Date                  : calendar date
    Daily_Peak_kW         : highest 2-min power reading that day
    Daily_Peak_Time       : timestamp when peak occurred
    Daily_P95_kW          : 95th-percentile power that day
    Daily_Mean_Active_kW  : mean power when system was drawing > 0
    Daily_Energy_kWh      : total whole-system energy consumed that day
    Active_Hours          : hours the system was active that day
    """
    meta_cols = ["House_Form", "House_Age", "HP_Brand", "HP_Size_kW"]

    # Daily peak timestamp
    active = df[df["Whole_System_Power_kW"] > 0].copy()
    active["Date"] = active["Timestamp"].dt.date

    daily_peak_idx = active.groupby(["Property_ID", "Date"])["Whole_System_Power_kW"].idxmax()
    peak_times = active.loc[daily_peak_idx, ["Property_ID", "Date", "Timestamp", "Whole_System_Power_kW"]].rename(
        columns={"Timestamp": "Daily_Peak_Time", "Whole_System_Power_kW": "Daily_Peak_kW"}
    )

    daily_stats = (
        active.groupby(["Property_ID"] + meta_cols + ["Date"])
        .agg(
            Daily_P95_kW=("Whole_System_Power_kW", lambda x: x.quantile(0.95)),
            Daily_Mean_Active_kW=("Whole_System_Power_kW", "mean"),
            Active_Intervals=("Whole_System_Power_kW", "count"),
            Daily_Energy_kWh=("Delta_Whole_System_Energy_Consumed", "sum"),
        )
        .reset_index()
    )
    daily_stats["Active_Hours"] = daily_stats["Active_Intervals"] * 2 / 60

    return daily_stats.merge(peak_times, on=["Property_ID", "Date"])


def hourly_demand_profile(df: pd.DataFrame) -> pd.DataFrame:
    """
    Hour-of-day demand profile across the full period.
    Shows when during the day peak demand typically occurs.

    Returns fleet-level stats per hour: mean, max, P95 power across all
    properties and all days.
    """
    active = df[df["Whole_System_Power_kW"] > 0].copy()
    return (
        active.groupby(["Property_ID", "Hour"])
        .agg(
            Mean_kW=("Whole_System_Power_kW", "mean"),
            Max_kW=("Whole_System_Power_kW", "max"),
            P95_kW=("Whole_System_Power_kW", lambda x: x.quantile(0.95)),
        )
        .reset_index()
    )



def property_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per property with metadata columns only."""
    return (
        df[PROPERTY_META_COLS]
        .drop_duplicates(subset=["Property_ID"])
        .set_index("Property_ID")
        .sort_index()
    )


def property_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-property totals and mean COP over the full week."""
    delta_cols = [f"Delta_{c}" for c in CUMULATIVE_ENERGY_COLS]
    cop_cols   = ["COP_Delta", "COP_Instantaneous"]
    meta_cols  = ["House_Form", "House_Age", "HP_Brand", "HP_Size_kW"]

    totals = (
        df.groupby(["Property_ID"] + meta_cols)
        .agg(
            **{c: (c, "sum") for c in delta_cols},
            **{c: (c, "mean") for c in cop_cols},
            Avg_External_Temp=("External_Air_Temperature", "mean"),
            Avg_Internal_Temp=("Internal_Air_Temperature", "mean"),
            Avg_Flow_Temp=("Heat_Pump_Heating_Flow_Temperature", "mean"),
        )
        .reset_index()
    )
    totals.rename(columns={f"Delta_{c}": c for c in CUMULATIVE_ENERGY_COLS}, inplace=True)
    return totals


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def plot_timeseries(
    df: pd.DataFrame,
    property_id: str,
    metrics: list[str],
    freq: str = "h",
    title: str | None = None,
) -> go.Figure:
    """
    Plot one or more metrics over time for a single property.

    Parameters
    ----------
    df          : raw cleaned DataFrame
    property_id : e.g. 'EOH2418'
    metrics     : list of column names to plot (separate y-axes if len > 1)
    freq        : resample frequency — '2min', 'h', 'D'
    title       : optional chart title
    """
    prop_df = df[df["Property_ID"] == property_id].copy()

    if freq != "2min":
        numeric_cols = prop_df.select_dtypes(include="number").columns.tolist()
        prop_df = prop_df.set_index("Timestamp")[numeric_cols].resample(freq).mean().reset_index()

    fig = make_subplots(specs=[[{"secondary_y": len(metrics) > 1}]])

    for i, metric in enumerate(metrics):
        if metric not in prop_df.columns:
            continue
        secondary = i > 0
        fig.add_trace(
            go.Scatter(
                x=prop_df["Timestamp"], y=prop_df[metric],
                name=metric.replace("_", " "), mode="lines",
            ),
            secondary_y=secondary,
        )

    fig.update_layout(
        title=title or f"{property_id} — {', '.join(metrics)}",
        xaxis_title="Time",
        hovermode="x unified",
        template="plotly_white",
        height=450,
    )
    return fig


def plot_by_group(
    df: pd.DataFrame,
    group_col: str,
    metric: str,
    chart_type: str = "box",
    title: str | None = None,
) -> go.Figure:
    """
    Box or violin plot of a metric broken down by a categorical group column.

    Parameters
    ----------
    df         : daily or hourly aggregated DataFrame (or property totals)
    group_col  : e.g. 'House_Form', 'HP_Brand'
    metric     : column to plot on y-axis
    chart_type : 'box' or 'violin'
    """
    clean = df[[group_col, metric]].dropna()

    if chart_type == "violin":
        fig = px.violin(
            clean, x=group_col, y=metric, box=True, points="outliers",
            color=group_col, color_discrete_sequence=CATEGORY_COLOURS,
            title=title or f"{metric.replace('_', ' ')} by {group_col.replace('_', ' ')}",
            template="plotly_white",
        )
    else:
        fig = px.box(
            clean, x=group_col, y=metric,
            color=group_col, color_discrete_sequence=CATEGORY_COLOURS,
            title=title or f"{metric.replace('_', ' ')} by {group_col.replace('_', ' ')}",
            template="plotly_white",
            points="outliers",
        )

    fig.update_layout(showlegend=False, height=420)
    return fig


def fleet_hourly_heatmap(hourly_df: pd.DataFrame, metric: str) -> go.Figure:
    """
    Heatmap: properties on y-axis, hour-of-day on x-axis,
    colour = mean value of metric.
    """
    pivot = (
        hourly_df.groupby(["Property_ID", "Hour"])[metric]
        .mean()
        .unstack("Hour")
        .fillna(0)
    )
    fig = go.Figure(
        go.Heatmap(
            z=pivot.values,
            x=[f"{h:02d}:00" for h in pivot.columns],
            y=pivot.index.tolist(),
            colorscale="RdYlBu_r",
            colorbar_title=metric.replace("_", " "),
        )
    )
    fig.update_layout(
        title=f"Mean {metric.replace('_', ' ')} — Hour of Day × Property",
        xaxis_title="Hour of day",
        yaxis_title="Property",
        height=900,
        template="plotly_white",
    )
    return fig
