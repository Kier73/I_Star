# `istar-subos` (v0.2.0)

**Non-Abelian Binary Icosahedral ($I^* \subset SU(2)$) Sub-OS Logic Plane & Unmodified Legacy Binary Absorber**

Canonical 7-Bit Cayley Table SHA-256: `90e3d2062e8bed34f9b32c707e441c18a86d996e246a71238041dc9095a8183f` (`contains_float == False`)

## Quick Verification (Linux / GCC / Python 3)
```bash
make verify     # Runs C11 core, Gate 2 (64-bit (I*)^8 + 10M RV32IM fuzz + Barrington v0.2), Gate 3 (Linux LD_PRELOAD), and zero-float audit
make rtl-sim    # Runs Icarus Verilog hardware testbench (requires iverilog)
python3 audit_istar.py  # Zero-import standalone receipt & ROM verifier
```

## Directory Layout
- `spec/` — Exact zero-float `(1/4) Z[sqrt(5)]^4` generator (`istar_spec.py`) and canonical `istar_tables.json`.
- `c11/` — 16 KiB L1-resident 7-bit ALU (`istar_alu.c`), 64-bit 8-lane `(I*)^8` SIMD/OpenMP engine, constant-time `istar_mul_ct`, and nested-IRQ/fork vCPU context ABI (`istar_lane8.c`).
- `python/` — Optimizing Hybrid Barrington Compiler v0.2 (`barrington_v2.py`), RV32I prototype (`istar_subos.py`), and exact $S^3/\Gamma$ spectral kernel (`s3_invariants.py`).
- `rtl/` — Synthesizable Verilog-2005 core (`istar_alu_rtl.v`), BRAM `.mem` ROMs, `tb_istar_alu.v`, and cycle-accurate model (`verify_rtl_sim.py`).
- `linux/` — Live x86_64 `LD_PRELOAD` syscall holonomy enforcer (`libistar_preload.c`), unmodified test & confused-deputy exploit ELFs, and Linux 6.x CO-RE eBPF/LSM kernel module (`ebpf_lsm/istar_lsm.bpf.c`).
- `receipts/` — Signed zero-float JSON verification receipts audited by `audit_istar.py`.
