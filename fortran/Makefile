# Standalone Fortran 90 Parity & Throughput Benchmark Makefile
# Usage on HPC:
#   make                       # Default: gfortran -O3 + parity + 10,000-column benchmark
#   make FC=ifx                # Intel oneAPI Fortran (ifx)
#   make FC=ifort              # Classic Intel Fortran (ifort)
#   make FC=ftn FFLAGS="-O3"   # Cray/HPE HPC wrapper
#   make bench BENCH_N=20000 BENCH_STEPS=100

ifeq ($(origin FC), default)
  FC := gfortran
endif
FFLAGS      ?= -O3
WEIGHTS_BIN ?= bep_bem_ml_weights.bin
FIXTURE_BIN ?= parity_fixture.bin
BENCH_N     ?= 10000
BENCH_STEPS ?= 50

.PHONY: all parity bench clean

all: parity

test_parity: module_sf_bep_bem_ml.F90 test_parity.F90
	$(FC) $(FFLAGS) module_sf_bep_bem_ml.F90 test_parity.F90 -o test_parity

parity: test_parity
	./test_parity $(WEIGHTS_BIN) $(FIXTURE_BIN) $(BENCH_N) $(BENCH_STEPS)

bench: test_parity
	./test_parity $(WEIGHTS_BIN) $(FIXTURE_BIN) $(BENCH_N) $(BENCH_STEPS)

clean:
	rm -f test_parity *.mod *.o
