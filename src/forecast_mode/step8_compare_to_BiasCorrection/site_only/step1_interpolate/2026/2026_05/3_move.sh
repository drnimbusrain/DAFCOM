year=2026
month=05  

for day in {01..31}; do
        dir="${year}${month}${day}"
        cd $dir
	mv *xlsx /scratch3/NCEPDEV/stmp/Beiming.Tang/Project/Dafcom/Data/step8_bc_compare/interpolated_files/
	rm -r __*
	rm 2*
        cd ../
done

