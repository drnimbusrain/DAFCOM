"""Optional geographic diagnostics for station errors and gridded forecasts."""

import logging

import matplotlib
import numpy as np
import pandas as pd
import xarray as xr

from .storage import atomic_path, product, write_csv

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_figure(figure, path):
    try:
        with atomic_path(path) as temporary:
            figure.savefig(temporary, dpi=150, bbox_inches="tight")
    finally:
        plt.close(figure)


def station_maps(config, domain, frame, columns):
    frame = frame.copy()
    frame["time_utc"] = pd.to_datetime(frame.time_utc)
    grid = config.domains[domain]
    for day, daily in frame.groupby(frame.time_utc.dt.date):
        daily = daily.copy()
        for column in columns:
            error = daily[column] - daily.obs_pm25
            daily[f"{column}_error"] = error
            daily[f"{column}_squared_error"] = error**2
        grouped = daily.groupby(["site_index", "lat", "lon"], as_index=False)
        summary = grouped.size().rename(columns={"size": "count"})
        for column in columns:
            means = grouped[[f"{column}_error", f"{column}_squared_error"]].mean()
            summary[f"{column}_bias"] = means[f"{column}_error"]
            summary[f"{column}_rmse"] = np.sqrt(means[f"{column}_squared_error"])
            summary.loc[
                summary["count"] < config.diagnostics.min_station_pairs, f"{column}_rmse"
            ] = np.nan
        write_csv(
            summary, product(config, "station_diagnostics", domain=domain, day=day, suffix="csv")
        )
        for metric in ("bias", "rmse"):
            names = [f"{column}_{metric}" for column in columns]
            values = summary[names].to_numpy()
            finite = values[np.isfinite(values)]
            if not len(finite):
                logging.warning(
                    "No stations with sufficient pairs for %s on %s/%s", metric, day, domain
                )
                continue
            maximum = max(float(np.max(np.abs(finite))), 1e-12)
            figure, axes = plt.subplots(
                1, len(columns), figsize=(5 * len(columns), 4), squeeze=False
            )
            for axis, column, name in zip(axes[0], columns, names, strict=True):
                points = axis.scatter(
                    summary.lon,
                    summary.lat,
                    c=summary[name],
                    cmap="coolwarm" if metric == "bias" else "YlOrRd",
                    vmin=-maximum if metric == "bias" else 0,
                    vmax=maximum,
                )
                figure.colorbar(points, ax=axis, label=metric.upper())
                axis.set(
                    xlim=(grid.west, grid.east),
                    ylim=(grid.south, grid.north),
                    xlabel="Longitude",
                    ylabel="Latitude",
                    title=f"{column} {metric} {day}",
                )
            figure.tight_layout()
            save_figure(
                figure,
                product(
                    config,
                    "station_diagnostics",
                    domain=domain,
                    day=day,
                    variable=metric,
                    suffix="png",
                ),
            )


def forecast_maps(config, day, domain, path):
    stride = config.diagnostics.map_stride
    with xr.open_dataset(path) as dataset:
        for name in ("lstm_pm25", "xgb_predictions_pm25"):
            data = dataset[name]
            hours = range(data.sizes["time"]) if "time" in data.dims else [0]
            for hour in hours:
                field = data.isel(lat=slice(None, None, stride), lon=slice(None, None, stride))
                if "time" in data.dims:
                    field = field.isel(time=hour)
                figure, axis = plt.subplots(figsize=(10, 5))
                image = axis.pcolormesh(
                    field.lon, field.lat, field.values, shading="auto", cmap="turbo"
                )
                figure.colorbar(image, ax=axis, label=field.attrs.get("units", ""))
                valid = pd.Timestamp(dataset.time.values[hour])
                axis.set(
                    xlabel="Longitude",
                    ylabel="Latitude",
                    title=f"{name} {valid:%Y-%m-%d %H:%M} UTC",
                )
                figure.tight_layout()
                save_figure(
                    figure,
                    product(
                        config,
                        "forecast_maps",
                        domain=domain,
                        day=day,
                        variable=f"{name}_{hour:03d}",
                        suffix="png",
                    ),
                )
