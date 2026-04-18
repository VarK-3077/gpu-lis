NVCC      ?= nvcc
NVCC_ARCH ?= -arch=sm_86
NVCC_FLAGS := -O3 -std=c++17 $(NVCC_ARCH) -Xcompiler "-Wall -Wextra -fopenmp -O3"

SRCDIR := src
BLDDIR := build

CU_SRCS  := $(SRCDIR)/lis_gpu.cu $(SRCDIR)/bench.cu
CPP_SRCS := $(SRCDIR)/lis_cpu.cpp

OBJS := $(CU_SRCS:$(SRCDIR)/%.cu=$(BLDDIR)/%.o) \
        $(CPP_SRCS:$(SRCDIR)/%.cpp=$(BLDDIR)/%.o)

TARGET := bench_lis

.PHONY: all clean
all: $(TARGET)

$(BLDDIR):
	mkdir -p $@

$(BLDDIR)/%.o: $(SRCDIR)/%.cu | $(BLDDIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BLDDIR)/%.o: $(SRCDIR)/%.cpp | $(BLDDIR)
	$(NVCC) $(NVCC_FLAGS) -x c++ -c $< -o $@

$(TARGET): $(OBJS)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@

clean:
	rm -rf $(BLDDIR) $(TARGET)
