#! /usr/bin/bash

for i in {6..12}; do
    n=$((2**i))
    bsub < ./jobs/job_gpu_"$n"_"$n"_0.lsf
done