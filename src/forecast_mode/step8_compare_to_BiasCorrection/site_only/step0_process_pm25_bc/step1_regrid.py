#author:beiming.tang
#date:04/23/2025

import numpy as np
from netCDF4 import Dataset
import xarray as xr
import xesmf as xe

'''
1) read inputs
'''
year='2026'
month='05'
date_list=['01','02','03','04','05','06','07','08','09','10',
           '11','12','13','14','15','16','17','18','19','20',
           '21','22','23','24','25','26','27','28','29','30',
           '31']
for date in date_list:

    variable = 'pm25'

    dir_data = '/scratch3/NCEPDEV/stmp/Beiming.Tang/Project/Dafcom/Data/step8_bc_compare/step0_bc_data/'
    ds = xr.open_dataset(dir_data+'pm25_bc.'+year+month+date+'.nc')
    dr = ds[variable][:]

    '''
    2) define output grid
    '''
    ds_out = xr.Dataset(
        {
             "lat":(["lat"], np.arange(49,25,-0.01),{"units":"degrees_north"}),
             "lon":(["lon"], np.arange(-125,-65,0.01),{"units":"degrees_east"}),
        }
    )

    '''
    3) regrid
    '''
    regridder = xe.Regridder(ds, ds_out,'bilinear')
    dr_out = regridder(dr, keep_attrs=True)

    lat_w = [49 - 0.01* X for X in range(2400)]
    lon_w = [-125+0.01* X for X in range(6000)]

    '''
    4) write into netcdf file
    '''

    ft = Dataset((variable+'_'+year+month+date+'_0p01.nc'),'w',format = 'NETCDF4')
    lat = ft.createDimension('latitude',2400)
    lon = ft.createDimension('longitude',6000)
    time = ft.createDimension('time',len(dr_out))

    lat_new = ft.createVariable('lat','f4',('latitude'))
    lat_new.units = ''
    lat_new.description = ''

    lon_new = ft.createVariable('lon','f4',('longitude'))
    lon_new.units = ''
    lon_new.description = ''

    variable_new = ft.createVariable(variable,'f4',('time','latitude','longitude'))
    variable_new.units = ''
    variable_new.description = ''

    lat_new[:] = np.array(lat_w)
    lon_new[:] = np.array(lon_w)
    variable_new[:,:,:] = np.array(dr_out)

    ft.close()
















































