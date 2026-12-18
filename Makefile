ARCH = sm_60
HOST_COMP = mpicc
NVCC = nvcc
MAC_MPICXX = mpicxx
export OMPI_CC = gcc

OMP_xl : 
	xlC_r -O1 -qstrict -qarch=pwr8 -qtune=pwr8 -qsmp=omp -I ./include -std=c++11 ./OMP.cpp ./source/solver.cpp -o OMP

xl : 
	xlC_r -O1 -qstrict -qarch=pwr8 -qtune=pwr8 -I ./include -std=c++11 ./OMP.cpp ./source/solver.cpp -o SEQ

OMP_xl_dump_errs : 
	xlC_r -O1 -qstrict -qarch=pwr8 -qtune=pwr8 -qsmp=omp -DDUMP_ERRS -I ./include -std=c++11 ./OMP.cpp ./source/solver.cpp -o OMP

OMP_xl_dump_diff : 
	xlC_r -O1 -qstrict -qarch=pwr8 -qtune=pwr8 -qsmp=omp -DDUMP_DIFF_EVERY=300 -I ./include -std=c++11 ./OMP.cpp ./source/solver.cpp -o OMP

MPI_xl : 
	mpixlC -O1 -qstrict -qarch=pwr8 -qtune=pwr8 -I ./include -std=c++11 ./MPI.cpp ./source/solver.cpp -o MPI

MPI_xl_dump_errs : 
	mpixlC -O1 -qstrict -qarch=pwr8 -qtune=pwr8 -DDUMP_ERRS -I ./include -std=c++11 ./MPI.cpp ./source/solver.cpp -o MPI

MPI_OMP_xl : 
	mpixlC -O1 -qstrict -qarch=pwr8 -qtune=pwr8 -qsmp=omp -I ./include -std=c++11 ./MPI.cpp ./source/solver.cpp -o MPI_OMP

GPU : GPU.cpp source/gpu.cu include/gpu.hpp include/problem.hpp include/matrix.hpp
	mkdir -p build
	$(NVCC) -O3 -std=c++11 -arch=$(ARCH) -ccbin $(HOST_COMP) -Xcompiler -O1 -I ./include -x cu GPU.cpp source/gpu.cu -o build/GPU -lstdc++ -lm

GPU_stub : GPU.cpp source/gpu_stub.cpp include/gpu.hpp include/problem.hpp include/matrix.hpp
	mkdir -p build
	$(MAC_MPICXX) -O1 -std=c++11 -I ./include GPU.cpp source/gpu_stub.cpp -o build/GPU_stub
