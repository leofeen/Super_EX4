#! /usr/bin/bash

get_number_of_running_jobs() {
    bjobs -noheader 2>/dev/null| grep -c -E '(PEND|RUN)'
}

for n in $( seq $1 ); do
    if [ -d ./batch_"$n" ]; then
        rm -r ./batch_"$n"
    fi
    mkdir ./batch_"$n"
    sh $2
    while [ "$(get_number_of_running_jobs)" -ge 1 ]; do sleep 60; done
    mv ./result* ./batch_"$n"
    rm ./MPI_OMP.*
done