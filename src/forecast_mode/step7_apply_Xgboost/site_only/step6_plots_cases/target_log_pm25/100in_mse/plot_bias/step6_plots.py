import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
from datetime import datetime as dt, timedelta
from pathlib import Path

dir_source = '/scratch3/NCEPDEV/stmp/Beiming.Tang/Project/Dafcom/Data/step7_xgb_apply/site_only/target_log_pm25/100in_mse/'
pattern_csv = 'xgb_lstm_ufs_predictions_May05to31.csv'

dir_output = '/scratch3/NCEPDEV/stmp/Beiming.Tang/Project/Dafcom/Data/step7_xgb_apply/site_only/target_log_pm25/100in_mse/'
Path(dir_output).mkdir(parents=True, exist_ok=True)

df = pd.read_csv(dir_source + pattern_csv)
df['time'] = pd.to_datetime(df['time'], format='%Y-%m-%d %H:%M:%S')

# Loop from May 5 to May 31 (inclusive)
for start_time in pd.date_range('2026-05-05', '2026-05-31', freq='D'):

    end_time = start_time + timedelta(days=1)
    file_name = start_time.strftime('%Y-%m-%d')

    print(f'Processing {file_name}', flush=True)

    df_time = df[
        (df['time'] >= start_time) &
        (df['time'] < end_time)
    ].copy()

    if df_time.empty:
        print(f'No data for {file_name}, skipping.')
        continue

    '''
    Calculate daily mean bias for each station
    '''

    # 1. Calculate bias for each hourly record
    df_time['bias_xgb_pm25'] = (
        df_time['xgb_predictions_pm25'] - df_time['obs_pm25']
    )

    df_time['bias_lstm_pm25'] = (
        df_time['lstm_pm25'] - df_time['obs_pm25']
    )

    df_time['bias_ufs_pm25'] = (
        df_time['ufs_pm25'] - df_time['obs_pm25']
    )

    # 2. Average hourly biases at each station for this day only
    #    Identify a station using its latitude and longitude.
    df_daily = df_time.groupby(
        ['lat', 'lon'],
        as_index=False
    )[
        ['bias_xgb_pm25', 'bias_lstm_pm25', 'bias_ufs_pm25']
    ].mean()         #this is where calcualte mean

    # 3. One value per station per day
    lat = df_daily['lat'].to_numpy()
    lon = df_daily['lon'].to_numpy()

    bias_xgb_pm25 = df_daily['bias_xgb_pm25'].to_numpy()
    bias_lstm_pm25 = df_daily['bias_lstm_pm25'].to_numpy()
    bias_ufs_pm25 = df_daily['bias_ufs_pm25'].to_numpy()

    print(
        f'{file_name}: '
        f'{len(df_time)} hourly records -> '
        f'{len(df_daily)} station daily means',
        flush=True
    )

    '''
    Plot
    '''
    fig, axs = plt.subplots(1, 3, figsize=(15, 6))

    plot_data = [
        (bias_xgb_pm25, 'XGB - obs'),
        (bias_lstm_pm25, 'LSTM - obs'),
        (bias_ufs_pm25, 'UFS-AQM - obs')
    ]

    for ax, (bias, title) in zip(axs, plot_data):

        m = Basemap(
            ax=ax,
            projection='merc',
            llcrnrlat=24,
            urcrnrlat=49,
            llcrnrlon=-125,
            urcrnrlon=-65,
            resolution='l'
        )

        m.drawcoastlines()
        m.drawstates()
        m.drawcounties()
        m.drawcountries()

        x, y = m(lon, lat)

        sc = m.scatter(
            x, y,
            c=bias,
            cmap='coolwarm',
            s=30,
            edgecolors='k',
            vmin=-5,
            vmax=5
        )

        fig.colorbar(
            sc,
            ax=ax,
            label='predict bias',
            orientation='horizontal'
        )

        ax.set_title(f'PM2.5 bias ({title})\n{file_name}')

    plt.tight_layout()

    output_file = dir_output + file_name + '_predict_bias_pm25.png'

    fig.savefig(output_file, dpi=600, bbox_inches='tight')

    # Important for batch plotting on URSA
    plt.close(fig)

    print(f'Saved: {output_file}', flush=True)

print('All daily plots completed!')
