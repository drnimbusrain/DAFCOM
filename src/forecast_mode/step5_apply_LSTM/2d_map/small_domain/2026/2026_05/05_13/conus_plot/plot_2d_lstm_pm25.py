#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov  6 10:04:29 2026

@author: beiming_tang
"""

import numpy as np
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from mpl_toolkits.basemap import Basemap
from pathlib import Path

year='2026'
month='05'
day='13'
date_str = f'{year}-{month}-{day}'

dir_source = Path('/scratch3/NCEPDEV/stmp/Beiming.Tang/Project/Dafcom/Data/step5_lstm_apply/2d_map/'+year+'/'+year+'_'+month+'/'+month+'_'+day+'/')
pattern_e = 'LSTM_PM25_0p01_EastCONUS.nc'
pattern_w = 'LSTM_PM25_0p01_WestCONUS.nc'

dir_output = dir_source / 'plots'
dir_output.mkdir(parents=True, exist_ok=True)

vmin = 0
vmax = 20

# Downsample for faster plotting
stride = 5  # Change to 1 for full resolution

with Dataset(dir_source / pattern_e) as f1, \
     Dataset(dir_source / pattern_w) as f2:

    # Read coordinates
    lat_e = f1['lat'][::stride, ::stride]
    lon_e = f1['lon'][::stride, ::stride]

    lat_w = f2['lat'][::stride, ::stride]
    lon_w = f2['lon'][::stride, ::stride]

    # 24 hourly maps
    for hour in range(24):

        lstm_hour_e = f1['lstm_pm25'][hour, ::stride, ::stride]
        lstm_hour_w = f2['lstm_pm25'][hour, ::stride, ::stride]

        lstm_hour_e = np.ma.masked_invalid(lstm_hour_e)
        lstm_hour_w = np.ma.masked_invalid(lstm_hour_w)

        fig, ax = plt.subplots(figsize=(14, 7))

        # One CONUS domain
        m = Basemap(
            projection='cyl',
            llcrnrlon=-126,
            urcrnrlon=-66,
            llcrnrlat=24,
            urcrnrlat=50,
            resolution='l',
            ax=ax
        )

        # Plot East CONUS
        im = m.pcolormesh(
            lon_e, lat_e, lstm_hour_e,
            latlon=True,
            cmap='turbo',
            vmin=vmin,
            vmax=vmax,
            shading='auto'
        )

        # Plot West CONUS on SAME MAP
        m.pcolormesh(
            lon_w, lat_w, lstm_hour_w,
            latlon=True,
            cmap='turbo',
            vmin=vmin,
            vmax=vmax,
            shading='auto'
        )

        # Geographic boundaries
        m.drawcoastlines(linewidth=0.7)
        m.drawcountries(linewidth=0.8)
        m.drawstates(linewidth=0.4)

        # Colorbar
        cbar = fig.colorbar(
            im,
            ax=ax,
            orientation='horizontal',
            pad=0.06,
            shrink=0.75
        )
        cbar.set_label('PM2.5 (µg/m³)')

        ax.set_title(
            f'LSTM PM2.5 Prediction - {date_str} Hour {hour:02d}:00 UTC',
            fontsize=15
        )
        filename = dir_output / f'LSTM_PM25_{date_str}_{hour:02d}UTC.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close(fig)

        print(f'Saved: {filename}')
