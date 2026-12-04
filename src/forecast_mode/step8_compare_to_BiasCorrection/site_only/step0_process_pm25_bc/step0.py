
import os
import pygrib
import numpy as np
from netCDF4 import Dataset, date2num
from datetime import datetime, timedelta

# ==================================================
# 1. Input / Output
# ==================================================

input_dir = "/scratch3/NCEPDEV/stmp/Beiming.Tang/Data/UFS_AQM/Bias_Correction_team/2026/2026_05/"
output_dir = "/scratch3/NCEPDEV/stmp/Beiming.Tang/Project/Dafcom_git/src/forecast_mode/step8_compare_to_BiasCorrection/site_only/step0_process_pm25_bc/"

os.makedirs(output_dir, exist_ok=True)

start_date = datetime(2026, 5, 1)
end_date = datetime(2026, 5, 31)


# ==================================================
# 2. Identify PM2.5 variable
# ==================================================

def is_pm25(grb):

    name = str(grb.name).lower()
    short_name = str(grb.shortName).lower()

    return (
        "pm2.5" in name
        or "pm25" in name
        or "particulate matter (fine)" in name
        or short_name in ("pm25", "pmtf")
    )


# ==================================================
# 3. Loop: May 01 - May 31
# ==================================================

current_date = start_date

while current_date <= end_date:

    date_str = current_date.strftime("%Y%m%d")
    current_date += timedelta(days=1)

    input_file = os.path.join(
        input_dir, f"aqm.t12z.ave_1hr_pm25_bc.{date_str}.227.grib2"
    )

    output_file = os.path.join(
        output_dir, f"pm25_bc.{date_str}.nc"
    )

    if not os.path.exists(input_file):
        print(f"Missing: {input_file}")
        continue

    print(f"\nProcessing: {date_str}")

    # ==============================================
    # 4. Read all 72 PM2.5 hourly records
    # ==============================================

    grbs = pygrib.open(input_file)

    try:
        pm25_grbs = [
            grb for grb in grbs if is_pm25(grb)
        ]

        print("Total PM2.5 hours:", len(pm25_grbs))

        if len(pm25_grbs) < 25:
            print("Warning: fewer than 25 records!")
            continue

        # ==========================================
        # 5. Select index 1:25
        #
        # Skip index 0
        # Keep index 1, 2, ..., 24
        # Total = 24 hours
        # ==========================================

        selected_grbs = pm25_grbs[1:25]

        # Latitude / Longitude
        lat, lon = selected_grbs[0].latlons()

        lat = np.asarray(lat, dtype=np.float32)
        lon = np.asarray(lon, dtype=np.float32)

        lon = ((lon + 180) % 360) - 180

        ny, nx = lat.shape

        # ==========================================
        # 6. Create NetCDF
        # ==========================================

        with Dataset(output_file, "w", format="NETCDF4") as nc:

            nc.createDimension("hour", 24)
            nc.createDimension("y", ny)
            nc.createDimension("x", nx)

            hour_var = nc.createVariable(
                "hour", "f8", ("hour",)
            )

            hour_var.units = (
                "hours since 1970-01-01 00:00:00"
            )
            hour_var.calendar = "standard"
            hour_var.standard_name = "time"

            lat_var = nc.createVariable(
                "lat", "f4", ("y", "x")
            )
            lat_var[:] = lat
            lat_var.units = "degrees_north"

            lon_var = nc.createVariable(
                "lon", "f4", ("y", "x")
            )
            lon_var[:] = lon
            lon_var.units = "degrees_east"

            pm_var = nc.createVariable(
                "pm25",
                "f4",
                ("hour", "y", "x"),
                zlib=True,
                complevel=4,
                fill_value=-9999.0
            )

            pm_var.units = str(selected_grbs[0].units)
            pm_var.long_name = "PM2.5 concentration"
            pm_var.coordinates = "lat lon"

            # ======================================
            # 7. Write selected 24 hours
            # ======================================

            for i, grb in enumerate(selected_grbs):

                data = np.ma.asarray(
                    grb.values, dtype=np.float32
                ).filled(np.nan)

                pm_var[i, :, :] = data

                hour_var[i] = date2num(
                    grb.validDate,
                    units=hour_var.units,
                    calendar=hour_var.calendar
                )

                print(
                    f"Original index={i+1:02d}, "
                    f"Output index={i:02d}, "
                    f"Time={grb.validDate}"
                )

        print(f"Saved: {output_file}")
        print(f"PM2.5 shape: (24, {ny}, {nx})")

    finally:
        grbs.close()

print("\nAll dates finished!")

