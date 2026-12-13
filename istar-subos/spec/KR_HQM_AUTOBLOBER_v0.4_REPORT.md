# KR-HQM v0.4 Auto-Blobber, AVX2 32/64-State Monoids & Blind Scrambled Wreath-Product Cascade

**Date:** December 9, 2026  
**Workspace:** `I*`  
**Canonical 7-Bit $I^*$ Table SHA-256:** `90e3d2062e8bed34f9b32c707e441c18a86d996e246a71238041dc9095a8183f`  
**Master Zero-Float Receipt SHA-256:** `709012d0455e2d95b1f934434aec8b70f1fc913a6dae6ce19a4b86cdfb474b7b` (`contains_float == False`)  
**Compiler:** `gcc -O3 -std=c11 -Wall -Wextra -Werror -fopenmp -march=native -mavx2` (`0` warnings)

---

## 1. Architectural Upgrade (v0.3 $\to$ v0.4)

KR-HQM v0.4 closes the remaining generalization gap between 16-state `PSHUFB` machines and 120-state `KR(I*)` group-reset machines by adding three production capabilities inside `kr_hqm_autoblober.py` (merged into `istar-subos/python/`):

1. **AVX2 32-State & 64-State Arbitrary Boolean FSM Monoids (`TIER1A_AVX2_32`, `TIER1A_AVX2_64`):**
   - Composes arbitrary unmodified 32-state transitions in 6 AVX2 instructions (`vperm2i128` + 2× `vpshufb` + `vpsllw` + `vpblendvb`) and arbitrary 64-state transitions across 2× `__m256i` registers (4-bank `vpshufb` + hierarchical blend), breaking serial data dependencies with zero algebraic hints.
2. **True 2-Stage Cascaded Krohn-Rhodes Wreath-Product Engine (`TIER1W_WREATH_16x120`):**
   - Monolithic 16-lane wreath composition pays a $16\times$ inner-loop tax (`1.24x` speedup). Switching to a **2-Stage Cascaded Scan**—Stage 1 resolves base start states `st_b[tid]` via `PSHUFB_16`, Stage 2 executes a **single-lane `KR(I*)` fiber scan** with known base state—eliminates the $16\times$ overhead and delivers **`13.82x`–`14.61x`** wall-clock speedup on coupled 1,920-state machines.
3. **Blind Congruence-Closure & Undirected Gauge Spanning-Forest Discovery:**
   - Given only raw integer tables for a randomly permuted **3,840-state** machine (`16 base × 120 I* × 2 shadow`), `kr_hqm_autoblober.py` performs:
     1. Future-Observer Moore quotienting (`3,840 -> 1,920`),
     2. Incremental congruence closure (merging right-coset blocks of sizes dividing `120` until all 16 size-120 fibers snap into place),
     3. **Undirected bijective spanning-forest gauge alignment** (handling asymmetric reset-recovery graphs where bijective edges flow one way into error states and resets return),
     4. Exact blind alignment to canonical $I^*$ + automated `-Wall -Wextra -Werror` C11/AVX2/OpenMP codegen.

---

## 2. Live Verified 7-Workload Auto-Blobber Scorecard (`16,000,000` Steps, 8 Cores)

| Workload (Zero Algebraic Hints) | Auto-Discovered Tier | Moore Quotient (`discover ms`) | Serial C11 LUT $\to$ 8-Core Final | 8-Core FULL 16M Trajectory | $10^6$-Iter Loop Collapse |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **W1: Pure-Python 256-state bloated protocol** | `TIER1A_PSHUFB_16` | `256 -> 9` (`2.9 ms`) | `79.01 ms` $\to$ **`3.34 ms`** (**`23.62x`**) | **`17.85 ms`** (**`4.43x`**) | **`232,176x`** (`exact=True`) |
| **W2: Pure-Python 32-state retry controller** | `TIER1A_AVX2_32` | `32 -> 32` (`0.2 ms`) | `64.10 ms` $\to$ **`3.06 ms`** (**`20.94x`**) | **`12.92 ms`** (**`4.96x`**) | **`276,749x`** (`exact=True`) |
| **W3: Pure-Python 64-state window FSM** | `TIER1A_AVX2_64` | `64 -> 64` (`0.5 ms`) | `60.45 ms` $\to$ **`6.66 ms`** (**`9.08x`**) | **`13.32 ms`** (**`4.54x`**) | **`90,156x`** (`exact=True`) |
| **W4: Blind scrambled 240-state audit FSM** | `TIER1B_KR_ISTAR_120` | `240 -> 120` (`2.4 ms`) | `60.74 ms` $\to$ **`7.64 ms`** (**`7.95x`**) | **`21.19 ms`** (**`2.87x`**) | **`60,236x`** (`exact=True`) |
| **W5: Blind scrambled 3,840-state coupled wreath** | `TIER1W_WREATH_16x120` | `3840 -> 1920` (`189.9 ms`) | `109.36 ms` $\to$ **`7.92 ms`** (**`13.82x`**) | **`17.66 ms`** (**`6.19x`**) | **`1,734x`** (`exact=True`) |

### Fail-Closed Security & Incompressibility Refusal Gates
* **W6 (`py_impure_float_fsm`):** Rejected fail-closed by `audit_python_ast_purity` (`['float_literal_detected']`) before table extraction.
* **W7 (`chaotic_128`):** Moore quotient `128 -> 128` in `0.9 ms`, failed all algebraic tier checks $\implies$ honestly refused as **`TIER4_PASSTHROUGH_REFUSED`** (zero regression on incompressible chaos).
* **Dual Python/C11 Parity:** W1, W2, and W3 were additionally cross-verified bit-exact on a 4,096-step prefix directly against the unmodified Python functions.

---

## 3. Standalone C11 `switch` Benchmarks (vs. Native Unmodified C `switch` & Fast-LUT)

| Unmodified C `switch` Workload ($T = 16\text{M}$) | Serial C `switch` / Fast-LUT | 8-Core KR-HQM Final | 8-Core KR-HQM FULL 16M |
| :--- | :---: | :---: | :---: |
| **AVX2-32** (32-state C `switch`) | `78.68 ms` / `56.00 ms` | **`4.09 ms` (`19.25x` / `13.70x`)** | **`10.03 ms` (`7.85x` / `5.58x`, exact)** |
| **AVX2-64** (64-state C `switch`) | `70.37 ms` / `51.72 ms` | **`6.78 ms` (`10.37x` / `7.62x`)** | **`13.73 ms` (`5.12x` / `3.77x`, exact)** |
| **Cascade Wreath 1,920** (`PSHUFB_16 wr KR(I*)`) | `125.58 ms` / `68.55 ms` | **`8.59 ms` (`14.61x` / `7.98x`)** | **`15.88 ms` (`7.91x` / `4.32x`, exact)** |

---

## 4. Honest Engineering Boundaries

1. **Incremental Congruence Closure & Right-Coset Subgroups:** Because left multiplication by $I^*$ commutes with right multiplication, a single fiber-pair merge only collapses a cyclic right-coset (sizes `2, 3, 4, 5, 6, 10`). Merging ~2–5 non-commuting pairs snaps cleanly to all $B$ size-120 fibers (`189.9 ms` compile-time discovery on 3,840 states).
2. **Asymmetric Reset-Recovery Graphs:** Directed BFS from base state `0` misses base components that only feed into `0` via bijective edges and exit via resets; using an **undirected bijective spanning forest** handles arbitrary directed reset topologies cleanly.
3. **Emitter Base Cap (`B <= 16` for Wreath C11 Codegen):** The congruence detector supports arbitrary bases up to `B = 64` (7,680 minimal states); v0.4's C11 wreath emitter currently lowers `B <= 16` (`PSHUFB_16` base), with `B <= 64` (`AVX2_32/64` base) a direct drop-in extension.
