CXX = clang++
CXXFLAGS = -O3 -Wall -Wextra
FRAMEWORKS = -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework Accelerate

.PHONY: all test clean

all: macbench_fp32

macbench_fp32: bench-metal.mm Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -fobjc-arc $< -o $@ $(LDFLAGS) $(FRAMEWORKS)

test: macbench_fp32
	python3 test_benchmark.py

clean:
	$(RM) macbench_fp32
