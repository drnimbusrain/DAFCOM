# -*- coding: utf-8 -*-
"""
Created on Fri May 23 16:34:56 2025

@author: Beiming.Tang
"""

import numpy as np
import pandas as pd

dir_xgb = '/scratch3/NCEPDEV/stmp/Beiming.Tang/Project/Dafcom/Data/step7_xgb_apply/site_only/target_log_pm25/100in_mse/'
pattern1 = 'xgb_lstm_ufs_predictions_May05to31.csv'
df1 = pd.read_csv(dir_xgb+pattern1)
print('df1',len(df1))

dir_pmbc = '/scratch3/NCEPDEV/stmp/Beiming.Tang/Project/Dafcom/Data/step8_bc_compare/'
pattern2 = '1_2026_May_01to31_HourlyData_PM25_BC.csv'
df2 = pd.read_csv(dir_pmbc+pattern2)
print('df2',len(df2))


merge_df = pd.merge(df1, df2, on=['site_index','time'],how='inner')   #only keep matching rows
print('merge',len(merge_df))

# test_df = merge_df.dropna()
merge_df.to_csv('2_merged_xbg_and_pmbc.csv',index=False)
