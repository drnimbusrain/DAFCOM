import numpy as np
import pandas as pd
from netCDF4 import Dataset
import joblib

# Temporary workaround for the missing distributed.yaml reported on URSA.
import dask
from dask.local import get_sync
dask.config.set(scheduler=get_sync)

'''
1) load XGB model
'''
dir_model = '/scratch3/NCEPDEV/stmp/Beiming.Tang/Project/Dafcom/Data/step6_xgb_train/target_log_pm25/test_100in_mse/'  # change here
pattern_xgb = 'xgb_model_2026_01to04.joblib'
model = joblib.load(dir_model+pattern_xgb)
print('finish load model')

'''
2) load X inputs (1km all input, no need bias)
'''
from step1_input import BLH, D2M, E, SP, T2M, TP, U10, V10
from step1_input import AOD, Land_Use_Cover, Elevation, Population,UFS_AQM_PM25
from step1_input import E_BC_hourly, E_NH3_hourly, E_NOX_hourly, E_VOC_hourly, E_PM25_hourly, E_SO2_hourly
from step1_input import LAT_hourly,LON_hourly,hour_matrix,day_matrix
from step1_input import LSTM_LOG_PM25_hourly,date_pattern

V1 = BLH
V2 = D2M
V3 = E
V4 = SP
V5 = T2M
V6 = TP
V7 = U10
V8 = V10
V9 = AOD
V10 = Land_Use_Cover
V11 = Elevation
V12 = Population
V13 = UFS_AQM_PM25
V14 = E_BC_hourly
V15 = E_NH3_hourly
V16 = E_NOX_hourly
V17 = E_VOC_hourly
V18 = E_PM25_hourly
V19 = E_SO2_hourly
V20 = LSTM_LOG_PM25_hourly
V21 = hour_matrix
V22 = day_matrix

data_sum_1 = np.stack([V1, V2, V3, V4, V5, V6, V7, V8, V9, V10,
                       V11,V12,V13,V14,V15,V16,V17,V18,V19,V20,
                       V21,V22],axis=0)
n_features, nt, ny, nx = data_sum_1.shape
n_grid = ny * nx
print('data_sum_1:',data_sum_1.shape)

data_sum_2 = data_sum_1.transpose(1,2,3,0)
print('data_sum_2:',data_sum_2.shape)
X_2d = data_sum_2.reshape(-1, n_features)
print('X_2d:', X_2d.shape)

# Same feature names and order as the site-only XGB application.
columns_feature = [
    'v1_blh','v2_d2m','v3_e','v4_sp','v5_t2m',
    'v6_tp','v7_u10','v8_v10','v9_aod','v10_luc',
    'v11_elevation','v12_population','v13_ufs_pm25',
    'v14_e_bc','v15_e_nh3','v16_e_nox','v17_e_voc',
    'v18_e_pm25','v19_e_so2',
    'lstm_predict_log_pm25','hour_utc','day_of_year'
]
X_2d = pd.DataFrame(X_2d,columns=columns_feature,copy=False)

'''
3) make prediction
'''
X_input = X_2d
print('X_input:',X_input.shape)

Y_pred_1 = model.predict(X_input)
print('Y_pred_1:',Y_pred_1.shape)

# Rows are ordered by time, lat, lon after transpose(1,2,3,0).
Y_pred_3 = Y_pred_1.reshape(nt, ny, nx)
print('Y_pred_3:',Y_pred_3.shape)

# Same conversion as the site-only code: log(PM2.5) -> PM2.5.
Y_pred_4 = np.exp(Y_pred_3)

'''
4) save into netcdf
'''
ft = Dataset('XGB_PM25_0p01_CONUS_'+date_pattern+'.nc','w',format='NETCDF4')  # change here

time = ft.createDimension('time', None)
lat = ft.createDimension('lat',ny)
lon = ft.createDimension('lon',nx)

LAT = ft.createVariable('lat','f4',('lat','lon'))
LAT.units = ''
LAT.description = ''

LON = ft.createVariable('lon','f4',('lat','lon'))
LON.units = ''
LON.description = ''

XGB_log_PM25 = ft.createVariable('xgb_log_pm25','f4',('time','lat','lon'))
XGB_log_PM25.units = ''
XGB_log_PM25.description = ''

XGB_PM25 = ft.createVariable('xgb_pm25','f4',('time','lat','lon'))
XGB_PM25.units = ''
XGB_PM25.description = ''

LAT[:,:] = LAT_hourly[0,:,:]
LON[:,:] = LON_hourly[0,:,:]
XGB_log_PM25[:,:,:] = Y_pred_3
XGB_PM25[:,:,:] = Y_pred_4

ft.close()
print('finish save XGB_PM25_0p01_EastCONUS.nc')
