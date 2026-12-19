# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Unified C11 + ARM64 NEON + SQLite/kqueue + Triton + Zero-Crate Rust build & gate for JuniorHome trit_mcp.

CC      := cc
CFLAGS  := -std=c11 -O3 -Wall -Wextra -Werror -Wno-unused-parameter -fPIC -Iinclude
LDFLAGS := -lm

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_S),Darwin)
  CFLAGS += -D_DARWIN_C_SOURCE
  ifeq ($(UNAME_M),arm64)
    CFLAGS += -mcpu=apple-m4
  endif
  SHARED_EXT   := dylib
  SHARED_FLAGS := -dynamiclib
else
  CFLAGS += -D_POSIX_C_SOURCE=200809L
  SHARED_EXT   := so
  SHARED_FLAGS := -shared
endif

LIB_OUT      := build/libjunior_trit.$(SHARED_EXT)
CLI_OUT      := build/trit_cli
MCPD_LIB_OUT := bin/libjunior_trit_mcp.$(SHARED_EXT)
MCPD_OUT     := bin/junior_trit_mcpd
BENCH_OUT    := bin/bench_trit_c

.PHONY: all dirs selftest bench rust clean gate

all: $(LIB_OUT) $(CLI_OUT) $(MCPD_LIB_OUT) $(MCPD_OUT) $(BENCH_OUT)

dirs:
	mkdir -p build bin

$(LIB_OUT): src/trit_kernel.c include/junior_trit.h | dirs
	$(CC) $(CFLAGS) $(SHARED_FLAGS) src/trit_kernel.c -o $(LIB_OUT) $(LDFLAGS)

$(CLI_OUT): src/trit_kernel.c src/trit_cli.c include/junior_trit.h | dirs
	$(CC) $(CFLAGS) src/trit_kernel.c src/trit_cli.c -o $(CLI_OUT) $(LDFLAGS)

$(MCPD_LIB_OUT): src/trit_kernel.c include/junior_trit.h | dirs
	$(CC) $(CFLAGS) $(SHARED_FLAGS) src/trit_kernel.c -o $(MCPD_LIB_OUT) $(LDFLAGS)

$(MCPD_OUT): src/trit_kernel.c src/index_store.c src/mcp_server.c include/junior_trit.h include/junior_index.h | dirs
	$(CC) $(CFLAGS) src/trit_kernel.c src/index_store.c src/mcp_server.c -o $(MCPD_OUT) -lsqlite3 $(LDFLAGS)

$(BENCH_OUT): src/trit_kernel.c src/bench_trit.c include/junior_trit.h | dirs
	$(CC) $(CFLAGS) src/trit_kernel.c src/bench_trit.c -o $(BENCH_OUT) $(LDFLAGS)

rust: $(MCPD_LIB_OUT)
	@if command -v cargo >/dev/null 2>&1; then \
		cargo test --manifest-path rust/Cargo.toml --release && \
		cargo run --manifest-path rust/Cargo.toml --release -- --bench; \
	else \
		echo '{"rust_status":"SKIPPED_NO_CARGO_ON_HOST","note":"Run make rust on Mint/3060Ti or after installing rustc"}'; \
	fi

selftest: all
	./$(CLI_OUT) --selftest
	python3 trit_mcp_server.py --selftest
	./$(MCPD_OUT) --selftest
	python3 kernels/triton_i2s_gemv.py --selftest
	python3 tests/test_mcp_stdio.py

bench: $(CLI_OUT) $(BENCH_OUT)
	./$(CLI_OUT) --bench 2048
	./$(BENCH_OUT)

clean:
	rm -rf build bin

gate: selftest bench
