month=05  

for day in {05..31}; do
        dir="${month}_${day}"
        cd ${dir}/east_conus_domain/
        sbatch run_step2.slurm
        cd ../
        
	cd west_conus_domain/
        sbatch run_step2.slurm
        cd ../../
done

