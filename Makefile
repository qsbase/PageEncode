CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
.PHONY: test
test: build/bitpack build/levels
	./build/bitpack
	./build/levels

build/bitpack: tests/bitpack.cpp include/pageencode/detail/codec/bitpack.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude -Ithird_party/zstd $< -o $@

build/levels: tests/levels.cpp include/pageencode/detail/levels.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude -Ithird_party/zstd $< -o $@
