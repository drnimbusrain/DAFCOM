'''
author: Beiming.Tang
date: 05/15/2025
'''
import numpy as np
import pandas as pd
from keras.models import load_model
from netCDF4 import Dataset
import joblib

'''
1) load LSTM model
'''
dir_lstm ='/scratch3/NCEPDEV/stmp/Beiming.Tang/Project/Dafcom/Data/step4_lstm_train/'
pattern_lstm = 'lstm_model_2026_01to04.h5'
lstm_model = load_model(dir_lstm+pattern_lstm, compile=False)

print('finish load model')

Scaler_X = joblib.load(dir_lstm+'/Scaler_X.save')
Scaler_Y = joblib.load(dir_lstm+'/Scaler_Y.save')
print('finish section 1')


'''
2) load X inputs (1km all input, no need bias)
'''

from step1_prepare_X_input_smalldomain import BLH, D2M, E, SP, T2M, TP, U10, V10
from step1_prepare_X_input_smalldomain import AOD, Land_Use_Cover, Elevation, Population,UFS_AQM_PM25
from step1_prepare_X_input_smalldomain import E_BC_hourly, E_NH3_hourly, E_NOX_hourly, E_VOC_hourly, E_PM25_hourly, E_SO2_hourly
from step1_prepare_X_input_smalldomain import LAT_hourly,LON_hourly,hour_matrix, day_matrix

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
V20 = hour_matrix
V21 = day_matrix


data_sum_1 = np.stack([V1, V2, V3, V4, V5, V6, V7, V8, V9, V10,
                       V11,V12,V13,V14,V15,V16,V17,V18,V19,V20,
                       V21],axis=0)                             
n_features, nt, ny, nx = data_sum_1.shape
n_grid = ny * nx
print('data_sum_1:', data_sum_1.shape)

data_sum_2 = data_sum_1.transpose(1,2,3,0)                      
print('data_sum_2:', data_sum_2.shape)
X_2d = data_sum_2.reshape(-1, n_features)
print('X_2d:', X_2d.shape)
if hasattr(Scaler_X, 'feature_names_in_'):
    X_2d = pd.DataFrame(
        X_2d,
        columns=Scaler_X.feature_names_in_,
        copy=False
    )
X_2d_scaled = Scaler_X.transform(X_2d)
print('X_2d_scaled:', X_2d_scaled.shape)

data_sum_3 = X_2d_scaled.reshape(nt, n_grid, n_features)
print('data_sum_3:', data_sum_3.shape)

data_sum_4 = data_sum_3.transpose(1,0,2)                        
print('data_sum_4:', data_sum_4.shape)


'''
3) make prediction
'''
X_input = data_sum_4
print('X_input:', X_input.shape)

if tuple(X_input.shape[1:]) != tuple(lstm_model.input_shape[1:]):
    raise ValueError(
        f'Input shape mismatch: {X_input.shape}; '
        f'model expects {lstm_model.input_shape}'
    )

Y_pred_1  = lstm_model.predict(X_input)         
n_forecast = Y_pred_1.shape[1] 
print('Y_pred_1:', Y_pred_1.shape)

Y_pred_2 = Y_pred_1.reshape(ny, nx, n_forecast)
print('Y_pred_2:', Y_pred_2.shape)

Y_pred_3 = Y_pred_2.transpose(2, 0, 1)
print('Y_pred_3 before inverse scaling:', Y_pred_3.shape)

Y_2d_scaled = Y_pred_3.reshape(-1, 1)
Y_2d_log = Scaler_Y.inverse_transform(Y_2d_scaled)
Y_pred_3 = Y_2d_log.reshape(n_forecast, ny, nx)
Y_pred_4 = np.exp(Y_pred_3)

'''
4) save into netcdf
'''
ft = Dataset('LSTM_PM25_0p01_EastCONUS.nc','w',format='NETCDF4')

time = ft.createDimension('time',None)
lat  = ft.createDimension('lat',ny)
lon  = ft.createDimension('lon',nx)

LAT = ft.createVariable('lat','f4',('lat','lon'))
LAT.units = ''
LAT.description = ''

LON = ft.createVariable('lon','f4',('lat','lon'))
LON.units = ''
LON.description = ''

LSTM_log_PM25 = ft.createVariable('lstm_log_pm25','f4',('time','lat','lon'))
LSTM_log_PM25.units = ''
LSTM_log_PM25.description = ''

LSTM_PM25 = ft.createVariable('lstm_pm25','f4',('time','lat','lon'))
LSTM_PM25.units = ''
LSTM_PM25.description = ''

LAT[:,:]= LAT_hourly[0,:,:]
LON[:,:]= LON_hourly[0,:,:]
LSTM_log_PM25[:,:,:]= Y_pred_3 
LSTM_PM25[:,:,:]= Y_pred_4 

ft.close()










