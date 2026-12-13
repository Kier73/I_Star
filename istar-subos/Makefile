CC      ?= gcc
CFLAGS  := -O3 -std=c11 -Wall -Wextra -Werror -Ic11
OMPFLAGS := -fopenmp -march=native

.PHONY: all verify test-c11 test-gate2 test-linux test-python audit rtl-sim clean

all: verify

test-c11:
	$(CC) $(CFLAGS) c11/istar_alu.c tests/test_istar_c11.c -o build_test_c11
	./build_test_c11

test-gate2:
	$(CC) $(CFLAGS) $(OMPFLAGS) c11/istar_alu.c c11/istar_lane8.c tests/test_gate2_lane8_ctx.c -o build_gate2_ctx
	$(CC) $(CFLAGS) $(OMPFLAGS) c11/istar_alu.c c11/istar_lane8.c tests/test_gate23_rv32im_fuzz10m.c -o build_gate23_fuzz
	./build_gate2_ctx
	./build_gate23_fuzz

test-linux:
	$(CC) $(CFLAGS) -shared -fPIC c11/istar_alu.c c11/istar_lane8.c linux/libistar_preload.c -o build_libistar_preload.so -ldl
	$(CC) -O2 -Wall -Wextra -Werror linux/unmodified_app.c -o build_unmod_app
	$(CC) -O2 -Wall -Wextra -Werror linux/unmodified_exploit.c -o build_unmod_exploit
	$(CC) -O2 -Wall -Wextra -Werror linux/syscall_bench.c -o build_syscall_bench
	@echo "AUTH_OK" > /tmp/_mk_auth.tok
	@rm -f /tmp/_mk_v1.dat /tmp/_mk_v2.dat
	LD_PRELOAD=$(CURDIR)/build_libistar_preload.so ISTAR_AUTH_PATH=/tmp/_mk_auth.tok ISTAR_VAULT_PATH=/tmp/_mk_v1.dat ./build_unmod_app /tmp/_mk_auth.tok /tmp/_mk_v1.dat
	@! LD_PRELOAD=$(CURDIR)/build_libistar_preload.so ISTAR_AUTH_PATH=/tmp/_mk_auth.tok ISTAR_VAULT_PATH=/tmp/_mk_v2.dat ./build_unmod_exploit /tmp/_mk_auth.tok /tmp/_mk_v2.dat

test-python:
	PYTHONPATH=python:spec python3 python/istar_subos.py
	PYTHONPATH=python:spec python3 python/barrington_v2.py
	python3 rtl/verify_rtl_sim.py

rtl-sim:
	cd rtl && iverilog -g2005 -Wall -o tb_istar_alu.vvp istar_alu_rtl.v tb_istar_alu.v && vvp tb_istar_alu.vvp

audit:
	python3 audit_istar.py

verify: test-c11 test-gate2 test-linux test-python audit

clean:
	rm -f build_* rtl/tb_istar_alu.vvp /tmp/_mk_auth.tok /tmp/_mk_v1.dat /tmp/_mk_v2.dat
