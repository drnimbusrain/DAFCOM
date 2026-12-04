import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
from pathlib import Path

# ---------------- Settings ----------------
dir_source = Path(
    '/scratch3/NCEPDEV/stmp/Beiming.Tang/Project/Dafcom/Data/'
    'step7_xgb_apply/site_only/100in_mse/'
)
pattern_csv = 'xgb_lstm_ufs_predictions_May05to31.csv'

dir_output = dir_source / 'plot_rmse'
dir_output.mkdir(parents=True, exist_ok=True)

MIN_PAIRS = 2                 # Minimum valid hourly pairs per station/day
VMIN, VMAX = 0.0, 10.0       # Same color scale for all days and models

models = [
    ('xgb_predictions_pm25', 'XGB', 'rmse_xgb_pm25'),
    ('lstm_pm25', 'LSTM', 'rmse_lstm_pm25'),
    ('ufs_pm25', 'UFS-AQM', 'rmse_ufs_pm25'),
]

value_cols = ['obs_pm25'] + [col for col, _, _ in models]
required = ['time', 'lat', 'lon'] + value_cols

# ---------------- Load and clean ----------------
df = pd.read_csv(dir_source / pattern_csv, usecols=required)
df['time'] = pd.to_datetime(df['time'], format='%Y-%m-%d %H:%M:%S')

numeric_cols = ['lat', 'lon'] + value_cols
df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')
df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

# Use the same valid hourly records for all three models.
# Assumes one row per station/hour; convert any -9999 fill values to NaN first.
df = df.dropna(subset=required)

# ---------------- Daily loop ----------------
for start_time in pd.date_range('2026-05-05', '2026-05-31', freq='D'):

    end_time = start_time + pd.Timedelta(days=1)
    file_name = start_time.strftime('%Y-%m-%d')

    df_time = df.loc[
        (df['time'] >= start_time) & (df['time'] < end_time)
    ]

    if df_time.empty:
        print(f'No valid data for {file_name}; skipping.', flush=True)
        continue

    # Calculate RMSE from hourly pairs at each station.
    rows = []

    for (lat, lon), group in df_time.groupby(['lat', 'lon'], sort=False):

        if len(group) < MIN_PAIRS:
            continue

        obs = group['obs_pm25'].to_numpy(dtype=float)

        row = {
            'lat': lat,
            'lon': lon,
            'n_pairs': len(group),
        }

        for pred_col, _, metric_col in models:
            pred = group[pred_col].to_numpy(dtype=float)
            row[metric_col] = np.sqrt(np.mean((pred - obs) ** 2))

        rows.append(row)

    df_daily = pd.DataFrame(rows)

    if df_daily.empty:
        print(f'No stations with valid RMSE for {file_name}; skipping.', flush=True)
        continue

    # Save actual RMSE values, including values above the plotted upper limit.
    df_daily.to_csv(
        dir_output / f'PM25_rmse_{file_name}.csv',
        index=False,
    )

    print(f'{file_name}: {len(df_daily)} stations plotted.', flush=True)

    # ---------------- Plot ----------------
    fig, axs = plt.subplots(1, 3, figsize=(15, 6))

    for ax, (_, model_name, metric_col) in zip(axs, models):

        m = Basemap(
            ax=ax,
            projection='merc',
            llcrnrlat=24,
            urcrnrlat=49,
            llcrnrlon=-125,
            urcrnrlon=-65,
            resolution='l',
        )

        m.drawcoastlines(linewidth=0.5)
        m.drawstates(linewidth=0.4)
        m.drawcountries(linewidth=0.6)
        # m.drawcounties(linewidth=0.1)  # Optional

        x, y = m(
            df_daily['lon'].to_numpy(),
            df_daily['lat'].to_numpy(),
        )

        sc = m.scatter(
            x, y,
            c=df_daily[metric_col].to_numpy(),
            cmap='YlOrRd',
            vmin=VMIN,
            vmax=VMAX,
            s=30,
            edgecolors='k',
            linewidths=0.3,
            zorder=5,
        )

        fig.colorbar(
            sc,
            ax=ax,
            orientation='horizontal',
            label=r'RMSE ($\mu$g m$^{-3}$)',
            extend='max',       # Indicates scores above VMAX
            pad=0.06,
            fraction=0.05,
        )

        ax.set_title(
            f'PM2.5 RMSE ({model_name} vs obs)\n{file_name}'
        )

    fig.tight_layout()

    output_file = dir_output / f'PM25_rmse_{file_name}.png'
    fig.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f'Saved: {output_file}', flush=True)

