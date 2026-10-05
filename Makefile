CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
.PHONY: test
test: build/bitpack
	./build/bitpack

build/bitpack: tests/bitpack.cpp include/pageencode/detail/codec/bitpack.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude -Ithird_party/zstd $< -o $@
