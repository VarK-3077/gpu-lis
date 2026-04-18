CC = g++
# Switched from Cilk Plus (removed in GCC >= 8) to OpenMP. Both parlaylib and
# pbbslib have OpenMP backends. Original flags kept in Makefile.cilkplus.
CFLAGS = -O3 -g3 -mcx16 -march=native -std=c++17 -ggdb -DPARLAY_OPENMP -DOPENMP -fopenmp -Wall -Wextra -Iparlaylib-mod/include -Ipbbslib

all:	weighted_lis

weighted_lis:	weighted_lis.cpp init_seq.cpp
	$(CC) $(CFLAGS) weighted_lis.cpp basic_tools.cpp -o weighted_lis

clean:
	rm -f weighted_lis
