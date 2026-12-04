dir_output='/scratch3/NCEPDEV/stmp/Beiming.Tang/Project/Dafcom/Data/step5_lstm_apply/2d_map/2026/2026_05/'

month=05
for day in {05..31}; do
	dir=${month}_${day}

	cd $dir/east_conus_domain/
	rm -r __pycache__
	rm *err
	rm *out
	mv *nc ${dir_output}/${dir}/
        cd ../

	cd west_conus_domain/
        rm -r __pycache__
        rm *err
        rm *out
        mv *nc ${dir_output}/${dir}/
        cd ../../


done


