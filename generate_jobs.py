CORES_PER_NODE = 20

JOB_CONFIGS = {
    "sequential": {
        "20 20": [0],
        "40 40": [0],
        "80 80": [0],
    },

    "OMP": {
        "400 600": [2, 4, 8, 16],
        "800 1200": [4, 8, 16, 32],
    },

    "MPI": {
        "400 600": [2, 4, 8, 16],
        "800 1200": [4, 8, 16, 32],
    },

    "MPI_OMP": {
        "400 600": ([1, 2, 4, 8], 2),
        "800 1200": ([1, 2, 4, 8], 4),
    },

    "MPI_OMP_EX": {
        "64 64": ([8], 4),
        "128 128": ([8], 4),
        "256 256": ([8], 4),
        "512 512": ([8], 4),
        "1024 1024": ([8], 4),
        "2048 2048": ([8], 4),
        "4096 4096": ([8], 4),
    },

    "GPU": {
        "64 64": [0],
        "128 128": [0],
        "256 256": [0],
        "512 512": [0],
        "1024 1024": [0],
        "2048 2048": [0],
        "4096 4096": [0],
    },
}

def generate_seq_file(m: str, n:str, index: int) -> None:
    with open(rf"./jobs/job_seq_{m}_{n}_{index}.lsf", "w") as file:
        file.write(f'#BSUB -x\n#BSUB -m "polus-c2-ib polus-c4-ib"\n#BSUB -W 00:15\n#BSUB -n 1\n#BSUB -o "SEQ.%J.out"\n#BSUB -e "SEQ.%J.err"\n#BSUB -R "affinity[core(1)]"\n./SEQ {m} {n} {index}')

def generate_omp_file(m: str, n:str, threads: int) -> None:
    with open(rf"./jobs/job_omp_{m}_{n}_{threads}.lsf", "w") as file:
        if threads <= CORES_PER_NODE:
            number_of_cores = threads
        else:
            number_of_cores = threads // 2
        file.write(f'#BSUB -x\n#BSUB -m "polus-c2-ib polus-c4-ib"\n#BSUB -W 00:15\n#BSUB -n 1\n#BSUB -o "OMP.%J.out"\n#BSUB -e "OMP.%J.err"\n#BSUB -R "affinity[core({number_of_cores})]"\nexport OMP_NUM_THREADS={threads} OMP_PROC_BIND=close\n/polusfs/lsf/openmp/launchOpenMP.py ./OMP {m} {n} {threads}')

def generate_mpi_file(m: str, n:str, procs: int) -> None:
    with open(rf"./jobs/job_mpi_{m}_{n}_{procs}.lsf", "w") as file:
        file.write(f'#BSUB -x\n#BSUB -m "polus-c2-ib polus-c4-ib"\n#BSUB -W 00:15\n#BSUB -n {procs}\n#BSUB -o "MPI.%J.out"\n#BSUB -e "MPI.%J.err"\nOMP_NUM_THREADS=1 mpiexec ./MPI {m} {n} {procs}')

def generate_mpi_omp_file(m: str, n:str, threads: int, procs: int) -> None:
    with open(rf"./jobs/job_mpi_omp_{m}_{n}_{threads}.lsf", "w") as file:
        if threads <= CORES_PER_NODE:
            number_of_cores = threads
        else:
            number_of_cores = threads // 2
        file.write(f'#BSUB -x\n#BSUB -m "polus-c2-ib polus-c4-ib"\n#BSUB -W 00:15\n#BSUB -n {procs}\n#BSUB -o "MPI_OMP.%J.out"\n#BSUB -e "MPI_OMP.%J.err"\n#BSUB -R "affinity[core({number_of_cores})]"\nexport OMP_NUM_THREADS={threads} OMP_PROC_BIND=close\nmpiexec ./MPI_OMP {m} {n} {threads}')

def generate_gpu_file(m: str, n:str, index: int) -> None:
    with open(rf"./jobs/job_gpu_{m}_{n}_{index}.lsf", "w") as file:
        file.write(f'#BSUB -x\n#BSUB -m "polus-c2-ib polus-c4-ib"\n#BSUB -W 00:15\n#BSUB -n 1\n#BSUB -o "GPU.%J.out"\n#BSUB -e "GPU.%J.err"\n#BSUB -R "affinity[core(1)]"\n#BSUB -gpu "num=1:mode=exclusive_process"\n./GPU {m} {n} {index}')


def generate_all_files() -> None:
        for key, _ in JOB_CONFIGS['sequential'].items():
            m, n = key.split()
            generate_seq_file(m, n, 0)

        for key, threads in JOB_CONFIGS['OMP'].items():
            m, n = key.split()
            for thread in threads:
                generate_omp_file(m, n, thread)

        for key, procs in JOB_CONFIGS['MPI'].items():
            m, n = key.split()
            for proc in procs:
                generate_mpi_file(m, n, proc)

        for key, (threads, procs) in JOB_CONFIGS['MPI_OMP'].items():
            m, n = key.split()
            for thread in threads:
                generate_mpi_omp_file(m, n, thread, procs)

        for key, (threads, procs) in JOB_CONFIGS['MPI_OMP_EX'].items():
            m, n = key.split()
            for thread in threads:
                generate_mpi_omp_file(m, n, thread, procs)

        for key, _ in JOB_CONFIGS['GPU'].items():
            m, n = key.split()
            generate_gpu_file(m, n, 0)


if __name__ == "__main__":
    generate_all_files()