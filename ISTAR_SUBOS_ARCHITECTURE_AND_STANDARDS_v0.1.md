# I\* Sub-OS Non-Abelian Logic Architecture, Needs Verification & Promotion Standards (v0.1.0)

**Date:** December 9, 2026  
**Drive Workspace:** `I*`  
**Canonical 7-Bit Table SHA-256:** `90e3d2062e8bed34f9b32c707e441c18a86d996e246a71238041dc9095a8183f`  
**Sub-OS Prototype Receipt SHA-256:** `e491bb81b0d58420b5226f0715741ad1c1f5baf737d6d716b613633a6bdf15a4`  
**C11 & Verilog RTL Receipt SHA-256:** `5684c413efeab0773107ba765079d275aed5f713c3bc4683d8c9212a3d27f7f3`  
**Policy:** Every performance metric, table hash, and boundary below is directly measured from executed Python \+ `gcc -O3 -std=c11 -Wall -Wextra -Werror` runs and exact `(1/4) Z[sqrt(5)]^4` integer algebra (`contains_float == False`).

---

## 1\. Core Architectural Premise: Asymmetric Containment

The binary icosahedral group ${I}^{*}\subset SU(2)$ ($|{I}^{*}|=120$) is the **unique** finite subgroup of $SU(2)$ that is *perfect* ($[{I}^{*},{I}^{*}]={I}^{*}$, derived series `120 -> 120 -> ...`). It absorbs legacy binary operating systems without refactoring via an **asymmetric two-plane split**:

1. **Absorbed Legacy Binary Plane (Bulk Data & Wide Arithmetic):** Unmodified ELF/POSIX/RV32I/x86-64 instructions and wide 32/64-bit arithmetic stay in conventional binary lanes (algebraically embedded inside the commuting central subgroup $Z(I^*) = \{+1, -1\} \cong \mathbb{Z}_2$, indices `0` and `1`).  
2. **Non-Abelian ${I}^{*}$ Control Plane (Policy, CFI Holonomy, Reversible Rollback, Noise-Locked State):** Runs underneath the OS in a 7-bit register space (`0..119` \= exact ${I}^{*}$, `120..127` \= absorbing hardware fail-closed TRAP codes) backed by a branchless 16 KiB L1-resident Cayley table (`ISTAR_MUL[128][128]`).

---

## 2\. Sorted & Verified Functional Needs Matrix

Every function required to move from concept to a bootable test computer is mapped below with its exact verification status in v0.1.0:

| Layer | Function / Need | Exact Contract | v0.1.0 Status & Measured Evidence |
| :---- | :---- | :---- | :---- |
| **L0: Exact Algebra** | Zero-float $\mathbb{Z}[\sqrt{5}]$ table generator (`istar_spec.py`) | Generate canonical 120-element ${I}^{*}$ \+ 8 absorbing traps (`120..127`) with zero IEEE-754 floats; hash `mul_128 + inv_128`. | **VERIFIED.** Exact `(1/4) Z[sqrt(5)]^4` closure; SHA-256 `90e3d2062e8bed34...`. |
| **L0: Exact Algebra** | Self-similar Barrington commutator kernel | Class-6 order-10 witness (`w = +phi/2`, indices `88..99`): `[89, 91] = 88`, conjugators `u_a = 7`, `u_b = 3`. | **VERIFIED.** Recursive nesting exact for arbitrary depth within budget. |
| **L1: 7-Bit ALU (C11)** | Branchless L1-resident `istar_mul`, `istar_inv`, `istar_conj`, `istar_comm`, `istar_tx_rollback` (`istar_alu.c`) | 16 KiB `alignas(64)` `ISTAR_MUL[128][128]`; zero warnings under `-Wall -Wextra -Werror`; bit-exact parity with Python over all 16,384 pairs. | **VERIFIED.** 0 warnings; **2.61 ns/op** (382.8 Mops/s single-core serial dependent); 16,384/16,384 parity exact; 100k-op rollback exact. |
| **L1: 7-Bit ALU (RTL)** | Synthesizable Verilog-2005 `istar_alu_core` (`istar_alu_rtl.v`, `tb_istar_alu.v`, `.mem` ROMs) | 7-bit datapath, synchronous BRAM ROM (`115,584` bits \= 4x Xilinx BRAM36K), sticky `trap_sticky`, 256-deep HW undo stack. | **ROM VERIFIED / SIM PENDING.** ROM `.mem` SHA-256 matches canonical hash identically; `iverilog`/`verilator` not installed in container (Gate 1 requirement). |
| **L2: Policy Compiler** | `BarringtonCompiler` (`istar_subos.py`) | Lower depth\-$\leq 5$ Boolean ASTs (`AND/OR/NOT/XOR`) to peephole-coalesced straight-line ${I}^{*}$ programs; fail-closed refusal at depth $>5$. | **VERIFIED.** 5-var depth-4 MMU policy lowered to **88 ops**; 32/32 truth-table exact in Python & C11 (**178.8 ns/eval** \= 5.59M checks/s); depth-6 refused. |
| **L3: Binary Absorber** | Unmodified RV32I execution inside `IStarHolonomyEnvelope` (`istar_subos.py`) | Execute untouched RV32I machine code while gating every `LW/SW` through Barrington MMU, every `ECALL` through non-Abelian holonomy \+ spinor ring `-1` flip, with zero-leak rollback. | **VERIFIED.** 6/6 scenarios passed: legitimate checksum `0x11110f12` exact; swapped syscalls (`TRAP_HOLONOMY_MISMATCH`), RO-write (`TRAP_POLICY_DENIED`), ring spoof (`TRAP_RING_VIOLATION`), OOB trap (`TRAP_TAMPER`) all trapped with `0x0` leaked bytes. |
| **L4: OS / Hypervisor Seam** | Multi-threaded per-vCPU holonomy context, interrupt nesting, fan-out copy, and OS syscall hook (Linux eBPF/LSM or KVM/QEMU hypercall) | Context-switch save/restore of `(H, ring_spinor, undo_sp, trap_sticky)`; nested interrupt frames; real ELF loader; multi-core memory ordering. | **NOT YET BUILT (Gate 2 / Gate 3 target).** |
| **L5: Physical / Hardware Target** | FPGA co-processor (PCIe/AXI4-Lite) or QEMU/KVM custom device \+ optional curved-cavity/600-cell physical substrate | Synthesized bitstream on Artix-7/Zynq/ECP5 or Linux kernel module `istar_lsm.ko` enforcing real process holonomy on a dedicated test machine. | **NOT YET BUILT (Gate 3 / Gate 4 target).** |

---

## 3\. Honest Engineering Boundaries (Non-Negotiable Constraints)

1. **Barrington ${4}^{d}$ Depth Wall:** Never compile bulk arithmetic, loops, or deep decoders ($d>5$) into Barrington group words. Keep Barrington strictly for shallow control/MMU/capability predicates ($d\leq 5$, word length $\leq 300$ ops, $\leq 600$ ns in C11 or $\leq 100$ cycles in pipelined RTL).  
2. **Reversible Fan-Out Seam:** Group multiplication is bijective; multi-consumer branching requires an explicit controlled-copy (`ancilla: 0 -> g`) at the boundary between ${I}^{*}$ control registers and conventional RAM.  
3. **Cache-Timing Side Channels on Shared CPUs:** A 16 KiB `ISTAR_MUL[128][128]` table spans 256 cache lines (64 B each). While branchless, shared-host L1 cache eviction attacks (Flush+Reload / Prime+Probe) can observe table indices if secret capability keys are processed on untrusted multi-tenant silicon. **Standard Mitigation for Gate 3+:** Either pin `ISTAR_MUL` to dedicated FPGA BRAM / hardware ROM (constant-time by physics) or use SIMD `vpshufb`/bit-sliced algebraic quaternion multiplication in $\mathbb{Z}[\sqrt{5}]$ for secret-dependent paths.  
4. **Holonomy Collision Space:** A single 7-bit ${I}^{*}$ register has 120 states ($\approx 6.91$ bits of entropy). A single register detects *structural order swaps* deterministically ($[a,b]\ne e$), but cannot replace a 256-bit cryptographic MAC against brute-force forgery. **Standard Mitigation for Gate 2+:** Pair the 7-bit ${I}^{*}$ holonomy register with a **multi-lane product register** $({I}^{*}{)}^{k}$ (e.g., $k=4$ lanes \= 28 bits \= $2.07\times 1{0}^{8}$ states, or $k=8$ lanes \= 56 bits \= $4.3\times 1{0}^{1}6$ states in one 64-bit CPU word\!) plus SHA-256 / Ed25519 commit receipts.

---

## 4\. Promotion Standards & Falsifiable Readiness Gates

### Gate 1 — Promotion to Dedicated Functional Repository (`istar-subos`)

Must pass **100% locally and in CI** before opening a multi-contributor / high-volume repo:

- [x] **G1.1 Canonical Zero-Float Spec:** Single source of truth (`istar_spec.py` $\rightarrow$ `istar_tables.json`) with verified SHA-256 `90e3d2062e8bed34...` and `contains_float == False`.  
- [x] **G1.2 Zero-Warning C11 Core:** `gcc -O3 -std=c11 -Wall -Wextra -Werror` builds cleanly; 16,384/16,384 Python $\leftrightarrow$ C11 parity; $<5$ ns/op serial L1 latency (achieved **2.61 ns/op**).  
- [x] **G1.3 End-to-End Legacy Absorption PoC:** Unmodified RV32I binary passes legitimate path and fails closed with zero leaked bytes across all 5 adversarial tests.  
- [ ] **G1.4 RTL Simulation & Lint Sign-Off:** Run `verilator --lint-only -Wall` and `iverilog` \+ `vvp tb_istar_alu.v` (`VERILOG_TB_PASS`, 0 warnings) plus Yosys synthesis check confirming LUT/BRAM closure at $\geq 100$ MHz.  
- [ ] **G1.5 Repo Hygiene & Packaging:** Standard layout (`spec/`, `python/`, `c11/`, `rtl/`, `tests/`, `benchmarks/`, `docs/`), `Makefile` \+ `pyproject.toml`, `pytest` \+ CTest \+ Verilator GitHub Actions CI, and zero-import standalone receipt auditor (`audit_istar.py`).

### Gate 2 — High-Volume Iteration & Multi-Lane Scaling

Required before iterating at high throughput across real OS workloads:

- [ ] **G2.1 Multi-Lane SIMD $({I}^{*}{)}^{8}$ Word Engine:** Pack 8 independent 7-bit ${I}^{*}$ lanes into one `uint64_t` (56-bit non-Abelian holonomy, $4.3\times 1{0}^{1}6$ states), reaching $\geq 1.5$ Gops/s on AVX2/AVX-512.  
- [ ] **G2.2 Optimizing Barrington Compiler v0.2:** Support DAG common-subexpression sharing, automatic `depth > 5` partitioning into binary-vs\-${I}^{*}$ hybrid graphs, and formal equivalence checking (Z3/exhaustive) for up to 16-variable OS security policies.  
- [ ] **G2.3 Full RV32IMAC / ELF Loader \+ Fuzz Harness:** Absorb unmodified `gcc -march=rv32im` ELF binaries (libc-free benchmarks: SHA-256, JSON parser, ring-buffer IPC) and survive $\geq 1{0}^{7}$ fuzzing mutations (libFuzzer / AFL++) with **0 trap bypasses** and **0 rollback leaks**.  
- [ ] **G2.4 Interrupt & Concurrency Formal Spec:** Define exact save/restore ABI for nested traps/IRQs and multi-core atomic holonomy handoff (`H_parent -> H_child` capability attenuation).

### Gate 3 — Software Integration into a Test Computer (Linux / QEMU / KVM)

Zero-hardware-cost deployment on a dedicated test PC or VM running standard Linux:

- [ ] **G3.1 Linux eBPF / LSM Holonomy Enforcer (`istar_lsm`):** Compile the 16 KiB `ISTAR_MUL` table into an eBPF map or kernel module (`istar_lsm.ko`). Attach per-task 64-bit $({I}^{*}{)}^{8}$ holonomy state to `task_struct` security blobs, tracking real Linux syscall graphs (`openat -> read -> mmap -> execve -> write`) on unmodified `/usr/bin/*` binaries.  
- [ ] **G3.2 Performance Budget Gate:** Median syscall overhead $\leq 35$ ns (L1-hot multi-lane lookup), macrobenchmark regression (UnixBench / kernel compile / SQLite) $\le 1.5\%$ on unmodified userland.  
- [ ] **G3.3 Live Exploit Containment Proof:** Demonstrate unmodified vulnerable C test binaries (ROP chain, TOCTOU syscall-reorder, confused-deputy capability escalation) trapped fail-closed by `istar_lsm` with zero false positives across a 24-hour soak test of standard POSIX utilities.

### Gate 4 — Hardware Co-Processor Test Computer Integration (FPGA \+ Custom Bus)

True physical separation of the ${I}^{*}$ control plane from the host CPU:

- [ ] **G4.1 AXI4-Lite / PCIe FPGA Bridge:** Wrap `istar_alu_core` (expanded to 8-lane parallel BRAM banks) onto an Artix-7 / Zynq-7000 / ECP5 dev board (cost $< \$150$), exposing MMIO control registers \+ hardware-enforced immutable undo stack.  
- [ ] **G4.2 Constant-Time & Fault-Injection Verification:** Oscilloscope / cycle-counter proof of exact 1-cycle timing invariance (0 cache-timing leakage) and physical glitch/bit-flip trap capture (`states 120..127`).  
- [ ] **G4.3 Boot-to-Shell Test Computer Milestone:** Boot a standard unmodified Linux or Zephyr/RISC-V image on the test computer with all MMU policy gates and syscall holonomy envelopes verified live by the hardware ${I}^{*}$ co-processor.