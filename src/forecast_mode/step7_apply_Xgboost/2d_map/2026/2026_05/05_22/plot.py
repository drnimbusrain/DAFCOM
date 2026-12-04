#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from mpl_toolkits.basemap import Basemap
from pathlib import Path

year='2026'
month='05'
day='22'
date_str = f'{year}-{month}-{day}'

# Run from the XGB NetCDF directory, or replace '.' with its full path.
dir_source = Path('/scratch3/NCEPDEV/stmp/Beiming.Tang/Project/Dafcom/Data/step7_xgb_apply/2d_map/')
pattern = f'XGB_PM25_0p01_CONUS_{month}_{day}.nc'

dir_output = dir_source / 'plots'
dir_output.mkdir(parents=True, exist_ok=True)

vmin = 0
vmax = 20

# Downsample for faster plotting
stride = 5  # Change to 1 for full resolution

with Dataset(dir_source / pattern) as f1:

    # Read coordinates: both lat and lon are 2D in this file.
    lat = f1['lat'][::stride, ::stride]
    lon = f1['lon'][::stride, ::stride]

    # 24 hourly maps; UTC labels assume index 0 corresponds to 00 UTC.
    for hour in range(24):

        xgb_hour = f1['xgb_pm25'][hour, ::stride, ::stride]
        xgb_hour = np.ma.masked_invalid(xgb_hour)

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

        # Plot the full CONUS from the single XGB file.
        im = m.pcolormesh(
            lon, lat, xgb_hour,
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
        cbar.set_label('PM2.5 (μg/m³)')

        ax.set_title(
            f'XGB PM2.5 Prediction – {date_str} Hour {hour:02d}:00 UTC',
            fontsize=15
        )

        filename = dir_output / f'XGB_PM25_{date_str}_{hour:02d}UTC.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close(fig)

        print(f'Saved: {filename}')
