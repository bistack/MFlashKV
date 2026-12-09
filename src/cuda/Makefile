ROOT := ../..
CUDA ?= /usr/local/cuda
DOCA ?= /opt/mellanox/doca
ARCH ?= sm_90
# Largest queue depth a link may use (storage sizing); each link runs at the
# depth its endpoint reports (256, 512, 1024 or 2048, at most DEPTH).
DEPTH ?= 2048
empty :=
space := $(empty) $(empty)
BUILD ?= $(ROOT)/build/cuda/$(subst $(space),+,$(strip $(ARCH)))/d$(DEPTH)
# Honor caller overrides while using g++ for the default C++ compiler.
ifeq ($(origin CXX),default)
CXX := g++
endif
CXX ?= g++
NVCC := $(CUDA)/bin/nvcc
# Keep the public layout and SDK headers in sync with every caller.
override CPPFLAGS += -I$(ROOT)/include -I$(CUDA)/include -I$(DOCA)/include -DMFLASHKV_IO_DEPTH=$(DEPTH) \
	-DDOCA_ALLOW_EXPERIMENTAL_API
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -fPIC -MMD -MP
# Include native code for each requested architecture and PTX for the first.
PTX := $(patsubst sm_%,compute_%,$(firstword $(ARCH)))
GENCODE := $(foreach sm,$(ARCH),-gencode arch=$(patsubst sm_%,compute_%,$(sm)),code=$(sm))
NVFLAGS := -std=c++17 -O2 $(GENCODE) -gencode arch=$(PTX),code=$(PTX) -ccbin $(CXX) -DDOCA_GPUNETIO_VERBS_ENABLE_DEBUG=1 -Xcompiler=-Wall,-Wextra,-fPIC
CUDA_LDFLAGS := -L$(CUDA)/lib64 -L$(CUDA)/lib64/stubs -Wl,-rpath,$(CUDA)/lib64
CUDA_LIBS := -lcudart
DOCA_LDFLAGS := -L$(DOCA)/lib/x86_64-linux-gnu -Wl,-rpath,$(DOCA)/lib/x86_64-linux-gnu
HOST_LIBS := $(DOCA_LDFLAGS) -ldoca_verbs -ldoca_common -libverbs -lmlx5 -lcuda
OBJECTS := $(addprefix $(BUILD)/,host.o batch_kernels.o)

EXAMPLES := $(addprefix $(BUILD)/,read write)
# The scatter tests share the SQ dump, which includes the library's device headers.
TESTS := $(addprefix $(BUILD)/,sgl_read sgl_write)

.PHONY: all tests
all: $(BUILD)/libmflashkv_cuda.a $(EXAMPLES)
tests: $(BUILD)/libmflashkv_cuda.a $(TESTS)
$(BUILD):
	mkdir -p $@

$(BUILD)/%.o: %.cc Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(BUILD)/%.o: %.cu Makefile | $(BUILD)
	$(NVCC) $(CPPFLAGS) $(NVFLAGS) -MMD -MP -c $< -o $@
$(BUILD)/%.o: $(ROOT)/examples/cuda/%.cc Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(BUILD)/%.o: $(ROOT)/tests/cuda/%.cc Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) -I$(ROOT)/examples/cuda -I$(ROOT)/tests/cuda $(CXXFLAGS) -c $< -o $@
$(BUILD)/%.o: $(ROOT)/tests/cuda/%.cu Makefile | $(BUILD)
	$(NVCC) $(CPPFLAGS) -I$(ROOT)/src/cuda -I$(ROOT)/tests/cuda $(NVFLAGS) -MMD -MP -c $< -o $@
$(BUILD)/libmflashkv_cuda.a: $(OBJECTS)
	$(RM) $@
	$(AR) rcs $@ $^

$(EXAMPLES): $(BUILD)/%: $(BUILD)/%.o $(BUILD)/libmflashkv_cuda.a
	$(CXX) $(LDFLAGS) $(CUDA_LDFLAGS) $^ $(HOST_LIBS) $(CUDA_LIBS) $(LDLIBS) -o $@
$(BUILD)/sgl_read $(BUILD)/sgl_write: $(BUILD)/%: $(BUILD)/%.o $(BUILD)/sgl_sq_dump.o $(BUILD)/libmflashkv_cuda.a
	$(CXX) $(LDFLAGS) $(CUDA_LDFLAGS) $^ $(HOST_LIBS) $(CUDA_LIBS) $(LDLIBS) -o $@

-include $(wildcard $(BUILD)/*.d)
