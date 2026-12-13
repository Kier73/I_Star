# $I^*$ (`I_Star`) — Non-Abelian Binary Icosahedral Sub-OS, KR-HQM Algebraic Compiler, $I^*$-Mesh & $I^*$-Swarm OS

**Asymmetric containment of legacy binary compute, distributed multi-agent swarms, and real-world algorithms beneath the exact 120-element binary icosahedral group $I^* = 2I \subset \mathrm{SU}(2)$.**

---

## Governing Mathematical Shape

### 1. Asymmetric Containment & 7-Bit Exact Algebra (`spec/istar_spec.py`)
$I^* \subset \mathrm{SU}(2)$ ($|I^*| = 120$) is the unique finite subgroup of $\mathrm{SU}(2)$ that is **perfect**:

$$[I^*, I^*] = I^*, \qquad Z(I^*) = \{+1, -1\} \cong \mathbb{Z}_2, \qquad I^* / Z(I^*) \cong A_5$$

Constructed strictly with zero floating-point arithmetic over $\frac{1}{4}\mathbb{Z}[\sqrt{5}]^4$, $I^*$ maps into a 7-bit register space (`0..119` = exact $I^*$, `120..127` = absorbing hardware fail-closed TRAP codes) backed by a branchless `16 KiB` L1-resident Cayley table `ISTAR_MUL[128][128]` (canonical SHA-256 `90e3d2062e8bed34f9b32c707e441c18a86d996e246a71238041dc9095a8183f`):
- **Absorbed Binary Plane:** Unmodified RV32I/POSIX/ELF arithmetic lives in $Z(I^*) = \{0, 1\}$.
- **Non-Abelian Control Plane:** Syscall graphs, MMU capability policies (Barrington depth $\le 5$ over class-6 order-10 witness $[89, 91] = 88$), reversible rollback, and distributed causal order execute in $(I^*)^k$ (up to $k=8$ lanes $= 56$ bits $= 4.3 \times 10^{16}$ states in one `uint64_t`), detecting structural order swaps deterministically ($[a, b] \neq e$).

### 2. KR-HQM Algebraic Compiler (GCC GIMPLE SSA $\to$ Associative Monoids)
`KR-HQM` (v0.3–v0.9) lifts sequential C loops from real GCC GIMPLE SSA (`gcc -O1 -std=c11 -fdump-tree-ssa`) into associative parallel monoids while failing closed on non-associative floats and truncating fixed-point shifts:
- **Linear Recurrences:** $x_{t+1} = a_1 x_t + a_2 x_{t-1} + c \pmod{2^{64}}$ lifts to $3\times 3$ matrix monoid composition ($O(\log N)$ horizon jump).
- **Tropical Viterbi HMM:** Backward suffix projective rank-1 contraction over $(\min, +)$ with fail-closed full-matrix fallback on non-synchronizing periodic HMMs.
- **Exact Dyck-2 Validation:** 2-pass $\mathrm{Spin}(4) = I^* \times I^*$ holonomy fast rejector + exact free-group boundary stack merge (catching $\ker(F_2 \to \mathrm{Spin}(4))$ adversarial words such as $\{^{30}[^{30}\}^{30}]^{30}$).

### 3. $I^*$-Mesh v1.0 & $I^*$-Swarm OS v1.0
Combines $(I^*)^8$ non-Abelian causal DAG holonomy, Čech $H^1$ equivocation localization, SipHash-2-4-128 keyed wire binding, Dual-Tree VRF committees, 5-adic LPS lineage (`a == 1 mod 4`), calibrated $I^*$ Voronoi $\mathcal{K}_3$ neural barriers, and Linux `seccomp-bpf` / eBPF LSM kernel enforcement.

---

## Verified Scorecard & Honest Boundaries

| Component / Gate | Status | Measured Evidence & Honest Boundaries |
| :--- | :--- | :--- |
| **Canonical $I^*$ Table, RTL ROMs & Receipts** | **PROVED & VERIFIED (Local)** | `istar-subos/audit_istar.py` passes **100%**: `spec/istar_tables.json` + `rtl/*.mem` bit-exact SHA-256 `90e3d2062e8bed34...`, group axioms, trap absorption `120..127`, and all 5 signed zero-float receipts (`contains_float == False`). |
| **Master Archive Integrity (v0.9, Mesh, Swarm)** | **PROVED & VERIFIED (Local)** | `tests/test_istar_conformance.py` verifies exact SHA-256 of all 3 release archives (`v0.9.0`, `I*-Mesh v1.0`, `I*-Swarm OS v1.0`) and all surfaced source/receipt files against their master receipts. |
| **v0.9.0 Constant-Time SIMD & Silicon** | **CERTIFIED (Linux / FPGA Synth)** | Track 1 CT SIMD: `1.58 ns/op` AVX-512 VBMI, `4.28 ns/op` AVX2, `16,384/16,384` parity, `dudect t=0.553`; Track 4 RTL: `16,384/16,384` + `64,000` 8-lane sim, Yosys ECP5 `541` cells & Xilinx xc7 `668` cells / `28` RAMB18E1; live `seccomp-bpf` `EPERM` enforcement. *Boundary:* Linux C11/BPF/Yosys builds target Linux/CI hosts. |
| **KR-HQM v0.8–v0.9 Compiler Frontier** | **CERTIFIED (Linux 8-Core)** | Real GCC-SSA `jq_json_scan` (`29.61 GB/s`, `53.01x`), `csv_row_scan` (`27.91 GB/s`), Protobuf (`7.98 GB/s`, `35.72x`), AR(2) `64B`-step in `456 ns`, Viterbi $K=16$ (`16.72x`), Exact Dyck-2 (`7.92 GB/s`). *Honest Boundary:* Explicitly proves truncating Q16 right-shift IIR breaks associativity and refuses lifting. |
| **$I^*$-Mesh v1.0 & $I^*$-Swarm OS v1.0** | **CERTIFIED + RED-TEAMED** | `93.01 Mpps` CT wire engine; `73.1 KiB/round` at $N=1024$ (`3,134x` smaller than PBFT); Swarm OS `0.05%` overall ASR (`0.00%` prompt-injection / replay / Step-0 false commit) & `41.87 ns/tool-call`. *Honest Boundary:* $B=8$ liveness cliff at $f=20.61\%$ (mitigated by Dual-Tree VRF $B=16/32$); Barrington policy depth strictly bounded to $d \le 5$ ($4^d$ depth wall). |
| **Lean 4 Formal Spine** | **STATICALLY AUDITED (Local)** | `istar_v0.9.0/track4_hw_kernel_formal/IStarCanonical.lean` passes `0 sorry`, `0 axiom`, `0 Float`. *Boundary:* Full `lake build` requires a Lean 4 toolchain. |

---

## Repository Layout

```text
I_star/
├── README.md                                  # This overview & governing equations
├── LICENSE                                    # MIT License (2026 Kier73)
├── MANIFEST.json                              # Canonical zero-float SHA-256 repo manifest
├── .github/workflows/ci.yml                   # Python auditor & Linux C11 zero-warning CI
├── tests/test_istar_conformance.py            # Zero-dependency conformance & archive-hash test suite
├── istar-subos/                               # Unified Sub-OS & KR-HQM v0.2–v0.8 codebase (spec, c11, rtl, linux, python, tools, audit_istar.py)
├── istar_v0.9.0/                              # Surfaced v0.9.0 Tracks 1–4 (CT SIMD, dual-metric holonomy, KR-HQM v0.9, RTL/Yosys/BPF/Lean 4)
├── istar_mesh_v1.0/                           # Surfaced I*-Mesh v1.0 (wire C11, Byzantine sim, DAG sheaf proof, red-team suite)
├── istar_swarm_os_v1.0/                       # Surfaced I*-Swarm OS v1.0 (neural bridge, warfare bench, trace auditor, seccomp runtime)
├── *.md / *.docx                              # Architecture, verification, KR-HQM, Mesh & Swarm OS reports (Drive-pinned)
├── *_receipt.json                             # Signed canonical zero-float certification & master receipts
└── *.zip                                      # Immutable versioned release bundles (v0.1.0..v0.9.0, Mesh v1.0, Swarm OS v1.0)
```

---

## Quickstart & Local Verification

```bash
# 1. Run the zero-dependency conformance & master-receipt integrity test suite
python -m unittest discover -s tests -v

# 2. Run the standalone zero-import I* table, RTL ROM & receipt auditor directly
python istar-subos/audit_istar.py

# 3. (Linux / WSL2 with GCC) Build & verify the zero-warning C11 I* ALU
gcc -O3 -std=c11 -Wall -Wextra -Werror \
    istar-subos/c11/istar_alu.c istar-subos/tests/test_istar_c11.c \
    -Iistar-subos/c11 -o test_istar_c11 && ./test_istar_c11
```

---

## Virtual Layer Ecosystem Links

- [**The-Virtual-Layer**](https://github.com/Kier73/The-Virtual-Layer) — Flagship multi-language Virtual Layer platform (`vl`, Rust `vl-core`, `vl-wasm`, 25-schema auditors)
- [**VLD-Genomic-Algebra**](https://github.com/Kier73/VLD-Genomic-Algebra) — GenomicTensor (`.gtn`) neural algebra & real EmbeddingGemma-2 zero-float translation/inference
- [**S.A.V.C.E**](https://github.com/Kier73/S.A.V.C.E) — Substrate Agnostic Virtual Computation Explorations (Theorems T-01..T-31, Stages 1–40, PIX-001..014)
- [**vDNA-Lang**](https://github.com/Kier73/vDNA-Lang) — Hardware-agnostic DNA-inspired zero-float Genome IR & tri-modal ribosomes

---

## License

MIT License — Copyright (c) 2026 Kier73. See [LICENSE](LICENSE).
