CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
.PHONY: test
test: build/codecs
	./build/codecs

build/codecs: tests/codecs.cpp $(wildcard include/pageencode/detail/codec/*.hpp) include/pageencode/detail/common.hpp include/pageencode/types.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -Iinclude -Ithird_party/zstd $< -o $@
