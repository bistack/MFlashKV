.DEFAULT_GOAL := help
.PHONY: help cuda cuda-tests ascend ascend950 all examples target target-hbm clean

help:
	@echo "make cuda                      Build the CUDA library and read/write examples"
	@echo "make cuda-tests                Build the CUDA scatter read and write tests"
	@echo "make ascend                    Build the Ascend library and read/write examples"
	@echo "make target TRANSPORT=verbs    Build the SSD target for CUDA"
	@echo "make target TRANSPORT=urma     Build the SSD target for Ascend"
	@echo "make target-hbm                Build the CUDA HBM target and owner"

cuda ascend:
	$(MAKE) -C src/$@ $(if $(BUILD),BUILD="$(abspath $(BUILD))")

cuda-tests:
	$(MAKE) -C src/cuda tests $(if $(BUILD),BUILD="$(abspath $(BUILD))")

ascend950: ascend

all examples:
	@echo "Choose a backend with 'make cuda' or 'make ascend'." >&2
	@exit 2

target:
	$(MAKE) -C target
target-hbm:
	$(MAKE) -C target hbm
clean:
	rm -rf build
