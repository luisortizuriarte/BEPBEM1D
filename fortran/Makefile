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
WRF_DIR     ?= /projects/lortizur/WRF_installs/WRFV4.7.1

.PHONY: all parity bench bench_wrf clean

all: parity

test_parity: module_sf_bep_bem_ml.F90 test_parity.F90
	$(FC) $(FFLAGS) module_sf_bep_bem_ml.F90 test_parity.F90 -o test_parity

parity: test_parity
	./test_parity $(WEIGHTS_BIN) $(FIXTURE_BIN) $(BENCH_N) $(BENCH_STEPS)

bench: test_parity
	./test_parity $(WEIGHTS_BIN) $(FIXTURE_BIN) $(BENCH_N) $(BENCH_STEPS)

bench_wrf: module_sf_bep_bem_ml.F90 wrf_bench_stubs.F90 bench_wrf_vs_ml.F90
	mkdir -p bench_build && \
	ln -sf $(WRF_DIR)/run/URBPARM_LCZ.TBL bench_build/URBPARM_LCZ.TBL && \
	ln -sf $(WRF_DIR)/run/URBPARM.TBL bench_build/URBPARM.TBL && \
	cd bench_build && \
	$(FC) $(FFLAGS) -ffree-form -ffree-line-length-none -fallow-argument-mismatch -fallow-invalid-boz -w -c ../wrf_bench_stubs.F90 && \
	$(FC) $(FFLAGS) -ffree-form -ffree-line-length-none -fallow-argument-mismatch -fallow-invalid-boz -w -c $(WRF_DIR)/phys/module_bep_bem_helper.F && \
	$(FC) $(FFLAGS) -ffree-form -ffree-line-length-none -fallow-argument-mismatch -fallow-invalid-boz -w -c $(WRF_DIR)/phys/module_sf_urban.F && \
	$(FC) $(FFLAGS) -ffree-form -ffree-line-length-none -fallow-argument-mismatch -fallow-invalid-boz -w -c $(WRF_DIR)/phys/module_sf_bem.F && \
	$(FC) $(FFLAGS) -ffree-form -ffree-line-length-none -fallow-argument-mismatch -fallow-invalid-boz -w -c $(WRF_DIR)/phys/module_sf_bep_bem.F && \
	$(FC) $(FFLAGS) -c ../module_sf_bep_bem_ml.F90 && \
	$(FC) $(FFLAGS) ../bench_wrf_vs_ml.F90 wrf_bench_stubs.o module_bep_bem_helper.o module_sf_urban.o module_sf_bem.o module_sf_bep_bem.o module_sf_bep_bem_ml.o -o bench_wrf_vs_ml && \
	./bench_wrf_vs_ml ../$(WEIGHTS_BIN) ../$(FIXTURE_BIN)

clean:
	rm -rf test_parity *.mod *.o bench_build bench_build_ifx
