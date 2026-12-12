CC      ?= mpicc
CFLAGS  ?= -O3 -march=native -fopenmp -Wall -Wextra -std=gnu11
LDLIBS  = -lfftw3 -lm

cavity: src/cavity.c
	mpicc $(CFLAGS) -o $@ $< $(LDLIBS)

clean:
	rm -f cavity

.PHONY: clean
