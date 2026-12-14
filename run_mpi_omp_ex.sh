#! /usr/bin/bash

for i in {6..12}; do
    n=$((2**i))
    bsub < ./jobs/job_mpi_omp_"$n"_"$n"_8.lsf
done