# Builds the CUDA matrix-multiply benchmark.
#
#   make                 build for a Tesla T4 (sm_75), the free Colab GPU
#   make ARCH=sm_80      build for another GPU (A100 = sm_80, L4 = sm_89, H100 = sm_90)
#   make run             build, then run with the default sizes
#   make clean           delete the binary
#
# GENCODE can be overridden to build one binary for several GPUs at once
# (the Dockerfile does this).

NVCC     ?= nvcc
ARCH     ?= sm_75
GENCODE  ?= -arch=$(ARCH)
NVCCFLAGS ?= -O3 -std=c++17 -lineinfo
LDLIBS   := -lcublas

TARGET := matmul

all: $(TARGET)

$(TARGET): matmul.cu
	$(NVCC) $(NVCCFLAGS) $(GENCODE) -o $@ $< $(LDLIBS)

run: $(TARGET)
	mkdir -p ../results
	./$(TARGET) --csv ../results/matmul.csv

clean:
	rm -f $(TARGET)

.PHONY: all run clean
