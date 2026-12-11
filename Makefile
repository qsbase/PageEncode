# PageEncode is header-only. Normal builds compile the vendored zstd at -O3.
CC ?= cc
CXX ?= c++
OPT ?= -O2
CXXFLAGS ?= -std=c++17 $(OPT) -Wall -Wextra -Wpedantic
ZSTD_DIR := third_party/zstd
ZSTD_CFLAGS := -I$(ZSTD_DIR)
B := build
ZSTD_OBJ := $(B)/zstd.o
HEADERS := $(wildcard include/pageencode/*.hpp include/pageencode/detail/*.hpp include/pageencode/detail/codec/*.hpp)

.PHONY: check-headers odr test test-s390x parity parity-s390x parity-check sanitize fuzz-build fuzz-seeds fuzz fuzz-gcc clean
# every header compiles on its own
check-headers: $(HEADERS:include/%.hpp=$(B)/hdr/%.ok) odr
$(B)/hdr/%.ok: include/%.hpp
	@mkdir -p $(dir $@)
	echo '#include <$*.hpp>' | $(CXX) $(CXXFLAGS) $(ZSTD_CFLAGS) -Iinclude -x c++ -fsyntax-only -
	@touch $@
# zstd at -O3 whatever OPT is (the single-file build enables its multithreading, hence -pthread)
$(ZSTD_OBJ): $(ZSTD_DIR)/zstd.c $(ZSTD_DIR)/zstd.h $(ZSTD_DIR)/zstd_errors.h
	@mkdir -p $(B)
	$(CC) -O3 -pthread -c $< -o $@
# two translation units including everything link together (no non-inline definitions in headers)
odr: $(B)/odr
$(B)/odr: tests/odr_a.cpp tests/odr_b.cpp $(HEADERS) $(ZSTD_OBJ)
	@mkdir -p $(B)
	$(CXX) $(CXXFLAGS) $(ZSTD_CFLAGS) -Iinclude tests/odr_a.cpp tests/odr_b.cpp $(ZSTD_OBJ) -pthread -o $@
# Golden bytes, round trips, corrupt input, chunk dictionaries, and level and ID streams.
# MODELS supplies optional model fixtures.
TESTS := $(B)/roundtrip $(B)/corrupt $(B)/golden $(B)/append $(B)/append_failure $(B)/levels $(B)/rvector $(B)/bss
$(B)/%: tests/%.cpp tests/gen.hpp tests/golden.hpp $(HEADERS) $(ZSTD_OBJ)
	@mkdir -p $(B)
	$(CXX) $(CXXFLAGS) $(ZSTD_CFLAGS) -Iinclude $< $(ZSTD_OBJ) -pthread -o $@
# RUN: a prefix for running the test binaries (an emulator for a cross build; see test-s390x)
RUN ?=
test: $(TESTS)
	$(RUN) $(B)/golden tests/golden.tsv
	$(RUN) $(B)/roundtrip $(MODELS)
	$(RUN) $(B)/corrupt $(MODELS)
	$(RUN) $(B)/append $(MODELS)
	$(RUN) $(B)/append_failure
	$(RUN) $(B)/levels
	$(RUN) $(B)/rvector $(MODELS)
	$(RUN) $(B)/bss
# The same on big-endian s390x: cross-compiled, run under qemu-user (apt: g++-s390x-linux-gnu qemu-user). No
# floating-point contraction, so doubles round as on x86-64.
S390X_CROSS ?= s390x-linux-gnu-
S390X_OPT ?= -O2 -ffp-contract=off
S390X_RUN ?= qemu-s390x -L /usr/s390x-linux-gnu
S390X = B=$(B)/s390x CC=$(S390X_CROSS)gcc CXX=$(S390X_CROSS)g++ OPT="$(S390X_OPT)" RUN="$(S390X_RUN)"
test-s390x:
	$(MAKE) test $(S390X) MODELS="$(MODELS)"
# Features, model inputs and picks as numbers (see tests/parity.cpp), for diffing two targets: make parity MODELS="...",
# make parity-s390x. parity-check fails unless x86 and s390x print the same. PARITY_ARGS=--pick adds the picks.
parity: $(B)/parity
	$(RUN) $(B)/parity $(PARITY_ARGS) $(MODELS)
parity-s390x:
	$(MAKE) parity $(S390X) MODELS="$(MODELS)" PARITY_ARGS="$(PARITY_ARGS)"
parity-check: $(B)/parity
	$(MAKE) $(B)/s390x/parity $(S390X)
	$(RUN) $(B)/parity $(PARITY_ARGS) $(MODELS) > $(B)/parity.txt
	$(S390X_RUN) $(B)/s390x/parity $(PARITY_ARGS) $(MODELS) > $(B)/parity.s390x.txt
	cmp $(B)/parity.txt $(B)/parity.s390x.txt
# the same under AddressSanitizer and UndefinedBehaviorSanitizer (zstd included), memory capped (ASan's own cap:
# ulimit -v cannot hold its shadow memory)
SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
$(B)/san/zstd.o: $(ZSTD_DIR)/zstd.c
	@mkdir -p $(B)/san
	$(CC) $(SAN) -pthread -c $< -o $@
$(B)/san/%: tests/%.cpp tests/gen.hpp tests/golden.hpp $(HEADERS) $(B)/san/zstd.o
	$(CXX) -std=c++17 $(SAN) $(ZSTD_CFLAGS) -Iinclude $< $(B)/san/zstd.o -pthread -o $@
sanitize: $(B)/san/golden $(B)/san/roundtrip $(B)/san/corrupt $(B)/san/append $(B)/san/append_failure $(B)/san/levels $(B)/san/rvector $(B)/san/bss
	ASAN_OPTIONS=hard_rss_limit_mb=6000:max_allocation_size_mb=2000 $(B)/san/golden tests/golden.tsv
	ASAN_OPTIONS=hard_rss_limit_mb=6000:max_allocation_size_mb=2000 $(B)/san/roundtrip $(MODELS)
	ASAN_OPTIONS=hard_rss_limit_mb=6000:max_allocation_size_mb=2000 $(B)/san/corrupt $(MODELS)
	ASAN_OPTIONS=hard_rss_limit_mb=6000:max_allocation_size_mb=2000 $(B)/san/append $(MODELS)
	ASAN_OPTIONS=hard_rss_limit_mb=6000:max_allocation_size_mb=2000 $(B)/san/append_failure
	ASAN_OPTIONS=hard_rss_limit_mb=6000:max_allocation_size_mb=2000 $(B)/san/levels
	ASAN_OPTIONS=hard_rss_limit_mb=6000:max_allocation_size_mb=2000 $(B)/san/rvector $(MODELS)
	ASAN_OPTIONS=hard_rss_limit_mb=6000:max_allocation_size_mb=2000 $(B)/san/bss
# libFuzzer targets (clang), with ASan and UBSan. make fuzz FUZZ_TIME=<seconds per target> MODELS="..." runs them one at a
# time, each capped by libFuzzer (2 GB resident, 1 GB per allocation, 20 s per input), from seed corpora written by
# fuzz-seeds; crashes land in $(B)/fuzz/artifacts. fuzz_encode loads the MODELS files.
FUZZ_CXX ?= clang++
FUZZ_CC ?= clang
FUZZ_TIME ?= 300
FUZZ_TARGETS := decode roundtrip model encode chunk rvector streams
FUZZ_SAN := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
FUZZ_LIMITS := -rss_limit_mb=2048 -malloc_limit_mb=1024 -timeout=20 -max_len=65536 -print_final_stats=1
$(B)/fuzz/zstd.o: $(ZSTD_DIR)/zstd.c
	@mkdir -p $(B)/fuzz
	$(FUZZ_CC) $(FUZZ_SAN) -pthread -c $< -o $@
$(B)/fuzz/fuzz_%: tests/fuzz/fuzz_%.cpp tests/fuzz/input.hpp $(HEADERS) $(B)/fuzz/zstd.o
	$(FUZZ_CXX) -std=c++17 $(FUZZ_SAN) -fsanitize=fuzzer $(ZSTD_CFLAGS) -Iinclude $< $(B)/fuzz/zstd.o -pthread -o $@
fuzz-build: $(FUZZ_TARGETS:%=$(B)/fuzz/fuzz_%)
$(B)/roundtrip $(B)/san/roundtrip: tests/arrow_delta_fixture.hpp
$(B)/roundtrip $(B)/corrupt $(B)/san/roundtrip $(B)/san/corrupt: tests/synthetic_model.hpp
$(B)/fuzz/seeds: tests/fuzz/seeds.cpp tests/arrow_delta_fixture.hpp tests/gen.hpp $(HEADERS) $(ZSTD_OBJ)
	@mkdir -p $(B)/fuzz
	$(CXX) $(CXXFLAGS) $(ZSTD_CFLAGS) -Iinclude $< $(ZSTD_OBJ) -pthread -o $@
fuzz-seeds: $(B)/fuzz/seeds
	mkdir -p $(FUZZ_TARGETS:%=$(B)/fuzz/corpus/%) $(B)/fuzz/artifacts
	$(B)/fuzz/seeds $(B)/fuzz/corpus $(MODELS)
# Without libFuzzer (no compiler-rt): each target linked with tests/fuzz/driver.cpp under ASan and UBSan, run on its
# seeds and DRIVER_ITERATIONS randomly mutated inputs (not coverage-guided). make fuzz-gcc MODELS="..."
DRIVER_ITERATIONS ?= 20000
$(B)/fuzzgcc/driver_%: tests/fuzz/fuzz_%.cpp tests/fuzz/driver.cpp tests/fuzz/input.hpp $(HEADERS) $(B)/san/zstd.o
	@mkdir -p $(B)/fuzzgcc
	$(CXX) -std=c++17 $(SAN) $(ZSTD_CFLAGS) -Iinclude $< tests/fuzz/driver.cpp $(B)/san/zstd.o -pthread -o $@
fuzz-gcc: $(FUZZ_TARGETS:%=$(B)/fuzzgcc/driver_%) fuzz-seeds
	for t in $(FUZZ_TARGETS); do \
	  ASAN_OPTIONS=hard_rss_limit_mb=4000:max_allocation_size_mb=1000:allocator_may_return_null=1 \
	  PAGEENCODE_FUZZ_MODELS="$$(echo $(MODELS) | tr " " ":")" $(B)/fuzzgcc/driver_$$t $(DRIVER_ITERATIONS) 1 \
	    $(B)/fuzz/corpus/$$t || exit 1; done
fuzz: fuzz-build fuzz-seeds
	@# A model's uncompressed fixture can be larger than its stored file.
	model_bytes=$$(LC_ALL=C find "$(B)/fuzz/corpus/model" -type f -exec wc -c {} + | \
	  awk 'BEGIN { n = 2000000 } $$2 != "total" && $$1 > n { n = $$1 } END { print n }'); \
	for t in $(FUZZ_TARGETS); do \
	  PAGEENCODE_FUZZ_MODELS="$$(echo $(MODELS) | tr " " ":")" $(B)/fuzz/fuzz_$$t $(FUZZ_LIMITS) $$( [ $$t = model ] && echo -max_len=$$model_bytes ) \
	    -max_total_time=$(FUZZ_TIME) -artifact_prefix=$(B)/fuzz/artifacts/$$t- $(B)/fuzz/corpus/$$t || exit 1; done
clean:
	rm -rf $(B)
