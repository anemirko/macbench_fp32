CXX = clang++
CXXFLAGS = -O3 -Wall -Wextra
FRAMEWORKS = -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework Accelerate

.PHONY: all test clean

all: macbench_fp32

macbench_fp32: bench-metal.mm adaptive.h Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -fobjc-arc $< -o $@ $(LDFLAGS) $(FRAMEWORKS)

test: macbench_fp32 test_adaptive
	./test_adaptive
	python3 test_benchmark.py

test_adaptive: test_adaptive.cpp adaptive.h Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -UNDEBUG $< -o $@

clean:
	$(RM) macbench_fp32 test_adaptive
