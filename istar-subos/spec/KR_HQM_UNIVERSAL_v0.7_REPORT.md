# KR-HQM v0.7 — Language-Universal C99 / LLVM-IR Ingestion, 3-Target Hardware-Agnostic HAL & Refactored Algebraic Algorithms

**Date:** December 9, 2026  
**Workspace:** `I*`  
**Canonical 7-Bit $I^*$ Table SHA-256:** `90e3d2062e8bed34f9b32c707e441c18a86d996e246a71238041dc9095a8183f`  
**v0.7 Master Zero-Float Receipt SHA-256:** `5a8336752adee9b056f7def520f5d70f315a34f45e350e2d6f9025b5696c6a62` (`contains_float == False`)  
**v0.4 Regression Receipt SHA-256:** `46622d2d4992c722720a1179de789b78efe718a9388089c42e54633885811c37` (`7/7` PASS, `0` warnings)  
**Compiler Discipline (`0` warnings across all 3 targets):**
- **Pure Zero-SIMD Scalar:** `gcc -O3 -std=c11 -Wall -Wextra -Werror -fopenmp -mno-avx2 -mno-avx -mno-ssse3 -mno-pclmul -DKR_TARGET_SCALAR=1`
- **Portable Vector (Zero `<immintrin.h>`):** `gcc -O3 -std=c11 -Wall -Wextra -Werror -fopenmp -march=native -DKR_TARGET_PORTABLE_VEC=1`
- **Native AVX2+PCLMUL Ceiling:** `gcc -O3 -std=c11 -Wall -Wextra -Werror -fopenmp -march=native -mavx2 -mpclmul -DKR_TARGET_NATIVE_AVX2=1`

---

## 1. Architectural Leap (v0.6 $\to$ v0.7): Language-Universal & Hardware-Agnostic

KR-HQM v0.7 decouples the algebraic monoid advantage from both Python AST frontends and x86 intrinsics, proving that the underlying complexity wins are **language-universal** and **hardware-agnostic**:

1. **Real C99 AST & LLVM-IR SSA Frontends (`kr_hqm_frontends.py`):**
   - Directly ingests verbatim C99 `if`/`switch` loop bodies (tested directly on `realworld_idio_baselines.c`) and raw LLVM-IR SSA (`phi`, `icmp`, `br`, `switch`, `select`, `getelementptr`, `load`, `store`, integer arithmetic) with fail-closed purity auditing (`4/4` refusals on C99 `double`/`1.5`, C99 `rand()`, LLVM `fadd double`, and LLVM `call` + unmarked aliasing `store`).
   - **Cross-Language Equivalence Verified:** RFC 8259 JSON ingested from **Python AST**, **Verbatim C99**, and **Raw LLVM-IR SSA** converged to the exact same `4`-state minimal Moore quotient, auto-synthesized `STAGE2_ESC_PARITY`, and emitted `12,504` bit-exact structural tokens.
2. **Hardware-Agnostic 3-Target Monoid HAL (`kr_hqm_hal.h`):**
   - Compiles ONE algebraic monoid IR across **Pure Zero-SIMD ISO C11 + 64-bit SWAR** (`KR_TARGET_SCALAR`), **Portable `vector_size(16)` + `__builtin_shuffle`** (`KR_TARGET_PORTABLE_VEC`, zero `<immintrin.h>`, mapping symmetrically to x86 `PSHUFB`, ARM64 NEON `TBL`, WASM `i8x16.swizzle`, and RISC-V RVV `vrgather`), and **Native AVX2 + PCLMULQDQ** (`KR_TARGET_NATIVE_AVX2`).
   - Replaces hardware `PCLMULQDQ` on scalar/portable targets with 6-op SWAR prefix-XOR (`kr_prefix_xor64_swar`), zero-borrow 64-bit SWAR byte classifiers, and exact escape-carry (`kr_compute_escaped_64`, verified bit-exact over `200,024` random & boundary fuzz cases).
3. **Breakthrough 1 — Trap-Zero Speculative Parallelization (`Im(F_suf) \ {q_err} <= 1`):**
   - For absorbing-trap parsers (**R1 UTF-8**, **R4 HTTP/1.1**), backward suffix composition collapses all non-trap states to a unique exit state $q^*$ in 1–5 bytes (`< 0.1 ms` pure scalar, zero SIMD). All 8 cores launch speculatively and certify exactness post-barrier with $O(1)$ absorbing-trap zero-fill repair—verified `24/24` bit-exact under adversarial mid-file corruption.
4. **Breakthrough 2 — Multi-State Self-Loop Run-Skipping (`STAGE2_SELFLOOP_SKIP`) & Generalized 4-State CSV Parity:**
   - Automatically detects contiguous ASCII self-loop ranges and nibble-LUTable self-loop sets (e.g., HTTP/1.1 method/URI/header-name/header-value & UTF-8 ASCII), jumping 8–16 bytes per iteration in pure SWAR/vector.
   - Lifted **R4 HTTP/1.1** from `1.99 GB/s` (v0.6 AVX2) to **`5.76 GB/s`** (`6.4x` vs. idiomatic serial C) in **Pure Zero-SIMD C11**!

---

## 2. Matrix B — 3-Target Hardware-Agnostic 64 MiB Real-World Scorecard (`8` Cores, `0` Warnings)

| Real-World Workload (`64 MiB`) | Frontend | Stage-2 + Stage-1 | **Pure Zero-SIMD C11 (`SCALAR`)** | **Portable Vec (Zero `<immintrin.h>`)** | **Native AVX2 + PCLMUL** | Exact Parity |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **R1: RFC 3629 UTF-8 Validator** | Python AST (`9` st) | `SELFLOOP_SKIP + TZ` | **`3.80 GB/s`** (`5.6x` idio) | **`5.11 GB/s`** (`7.6x` idio) | **`6.02 GB/s`** (`8.9x` idio) | `100%` |
| **R2: RFC 4180 CSV Bitmask** | **Verbatim C99** (`4` st) | `STAGE2_QUOTE_PARITY` | **`5.47 GB/s`** (`12.6x` idio) | **`6.83 GB/s`** (`15.7x` idio) | **`17.86 GB/s`** (`41.0x` idio) | `100%` `memcmp` |
| **R3: RFC 8259 JSON Bitmask** | **Raw LLVM-IR SSA** (`4` st) | `STAGE2_ESC_PARITY` | **`4.07 GB/s`** (`8.7x` idio) | **`9.66 GB/s`** (`20.7x` idio) | **`18.80 GB/s`** (`40.4x` idio) | `100%` `memcmp` |
| **R4: RFC 9112 HTTP/1.1 Framer** | **Verbatim C99** (`20` st) | `SELFLOOP_SKIP + TZ` | **`5.76 GB/s`** (`6.4x` idio) | **`1.04 GB/s`** (`1.2x` idio) | **`3.35 GB/s`** (`3.7x` idio) | `100%` `memcmp` |
| **R5: Multi-Pattern Log Regex** | Thompson DFA (`43` st) | `STAGE2_TRIGGER_SKIP` | **`2.63 GB/s`** (`8.5x` dfa) | **`4.14 GB/s`** (`12.3x` dfa) | **`4.23 GB/s`** (`13.1x` dfa) | `100%` `memcmp` |

---

## 3. Matrix C — Refactored Conventional Algorithms & Complexity-Decomposition Proofs (`64 MiB`, `8` Cores)

Classical serial complexity $T(N) = O(N)$ conflates four orthogonal algebraic dimensions:
$$\mathcal{C}_{\text{KR-HQM}}(\mathcal{A}) = \big(D_{\text{dep}}(N),\; W_{\text{eff}}(N),\; H_{\text{sync/trap}},\; \mathcal{O}_{\text{alg}}\big)$$

| Conventional Algorithm (LLVM-IR Auto-Discovered) | Refactored Algebraic Monoid | Textbook Serial Baseline | **KR-HQM Pure Zero-SIMD (`SCALAR`)** | Key Structural Proof / Boundary |
| :--- | :--- | :---: | :---: | :--- |
| **A1: Adler-32 Checksum** (`TIER1S_ADLER32_MAT2`) | $2\times 2$ upper-triangular $\mathbb{Z}_{65521}$ matrix monoid | `233.70 ms` naive / `61.22 ms` `zlib` | **`8.54 ms`** (**`7.86 GB/s`**, **`27.4x`** naive / **`7.2x`** `zlib`) | Bit-exact `0x5c2e68d6` |
| **A2: Kadane Max-Subarray** (`TIER1S_TROPICAL_I64`) | Tropical 4-tuple `(sum, pref, suf, best)` | `82.90 ms` | **`13.22 ms`** (**`5.07 GB/s`**, **`6.3x`**) | Bit-exact `best = 5,767` |
| **A3: Unbounded Dyck-1 / JSON Nesting** | Bicyclic Monoid $(\Delta, m_{\min}, m_{\max})$ + quote-parity | `282.05 ms` | **`0.87 GB/s`** (`3.7x`) | **Shatters v0.5–v0.6 R7 63-state CFG wall:** verified **`depth = 1,000,000`** (`15,873x` past R7) + catches mid-file underflow (`delta=0, min=-1`) |
| **A4: Rolling Poly Hash / LCG** (`TIER1S_AFFINE_U64`) | Affine Ring $\mathrm{Aff}(\mathbb{Z}_{2^{64}})$ + $O(\log N)$ binary pow | `97.72 ms` | **`4.52 GB/s`** (`6.6x`) | **`64 GB`** periodic loop ($10^9 \times 64\text{ B}$) collapsed in **`440 ns`** exact! |
| **A5: Dyck-2 Fused Bicyclic + $\mathrm{Spin}(4) = I^* \times I^*$** | Per-type bicyclic + 2-byte non-Abelian $\phi: F_2 \to I^* \times I^*$ | 0% crossed-swap recall (Abelian) | **`2.35 GB/s`** (zero stack, $O(1)$ space!) | **1,000/1,000** crossed-bracket swaps caught (vs `0/1,000` Abelian); `{[}]x10` breaks single-$I^*$ but caught by $\mathrm{Spin}(4)$; honest kernel collision proved at `{[}]x30` ($\mathrm{lcm}(10,6)=30$) |
| **A6: ARX-64 Nonlinear Mixer** | Honest Complexity Wall | — | **`TIER4_STATE_BOUND_REFUSED`** | Zero false lifts on nonlinear cryptographic mixing |

---

## 4. Matrix D — Adversarial Torture & Regression Verification (`100%` PASS)

- **HAL Escape-Carry Fuzz (`kr_compute_escaped_64`):** `200,024 / 200,024` bit-exact (fixed the bit-63 even-carry bug caught by Matrix D prior to receipt signing).
- **Trap-Zero Mid-File Corruption + 3-Target Dense Chaos:** **`30 / 30`** `100%` bit-exact `memcmp` across `scalar`, `portable_vec`, and `native_avx2` (covering byte-0, chunk-boundary, mid-chunk, and last-byte UTF-8 & HTTP corruption + 512 KiB dense random JSON & CSV chaos).
- **v0.4 7-Workload Auto-Blobber Regression Suite:** `7/7` PASS (`receipt = 46622d2d4992c722720a1179de789b78efe718a9388089c42e54633885811c37`).
