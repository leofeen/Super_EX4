#! /usr/bin/bash

for i in {0..3}; do
    n=$((2**i))
    bsub < ./jobs/job_mpi_omp_400_600_"$n".lsf
done

for i in {0..3}; do
    n=$((2**i))
    bsub < ./jobs/job_mpi_omp_800_1200_"$n".lsf
done