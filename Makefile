NVCC      ?= nvcc
NVCC_ARCH ?= -arch=sm_86
NVCC_FLAGS := -O3 -std=c++17 $(NVCC_ARCH) -lineinfo --expt-relaxed-constexpr \
              -Xcompiler "-Wall -Wextra -fopenmp -O3"

SRCDIR := src
BLDDIR := build

# Shared library objects used by every binary.
LIB_CU_SRCS  := $(SRCDIR)/lis_gpu.cu $(SRCDIR)/batch_gpu.cu
LIB_CPP_SRCS := $(SRCDIR)/lis_cpu.cpp $(SRCDIR)/batch_hybrid.cpp \
                $(SRCDIR)/pool.cpp
LIB_OBJS     := $(LIB_CU_SRCS:$(SRCDIR)/%.cu=$(BLDDIR)/%.o) \
                $(LIB_CPP_SRCS:$(SRCDIR)/%.cpp=$(BLDDIR)/%.o)

# Per-binary main objects.
BENCH_OBJ       := $(BLDDIR)/bench.o
BATCH_BENCH_OBJ := $(BLDDIR)/batch_bench.o

TARGETS := bench_lis batch_bench

.PHONY: all clean
all: $(TARGETS)

$(BLDDIR):
	mkdir -p $@

$(BLDDIR)/%.o: $(SRCDIR)/%.cu | $(BLDDIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BLDDIR)/%.o: $(SRCDIR)/%.cpp | $(BLDDIR)
	$(NVCC) $(NVCC_FLAGS) -x c++ -c $< -o $@

bench_lis: $(LIB_OBJS) $(BENCH_OBJ)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@

batch_bench: $(LIB_OBJS) $(BATCH_BENCH_OBJ)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@

clean:
	rm -rf $(BLDDIR) $(TARGETS)
