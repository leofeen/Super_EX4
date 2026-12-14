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

GPU : 
	nvcc -I ./include ./source/solver.cpp ./GPU.cpp -c
	nvcc -arch=native -Xptxas -v ./source/compute.cu -c -o compute.o
	nvcc compute.o GPU.o solver.o -o GPU
	rm compute.o GPU.o solver.o
	mv GPU ./build