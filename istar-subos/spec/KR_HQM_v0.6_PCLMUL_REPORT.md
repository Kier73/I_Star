# KR-HQM v0.6 — Zero-Hint Automatic Stage-2 `PCLMULQDQ` & AVX2 Synthesis (`22+ GB/s` JSON/CSV)

**Date:** December 9, 2026  
**Workspace:** `I*`  
**Canonical 7-Bit $I^*$ Table SHA-256:** `90e3d2062e8bed34f9b32c707e441c18a86d996e246a71238041dc9095a8183f`  
**v0.6 Master Zero-Float Receipt SHA-256:** `e9e2470741175e76b7904d0b38074cebd486f42970bd344bbecfeca32a8f574e` (`contains_float == False`)  
**v0.4 Regression Receipt SHA-256:** `c0e5914759523560746446dda92ecb8aaa9b68b921ead240ab50d7f5843e853a` (`7/7` PASS, `0` warnings)  
**Compiler:** `gcc -O3 -std=c11 -Wall -Wextra -Werror -fopenmp -march=native -mavx2 -mpclmul` (`0` warnings)

---

## 1. The Stage-2 Breakthrough: Synthesizing `simdjson`-Class Kernels Automatically From Unmodified Python ASTs

In v0.5, Stage 1 (boundary state resolution) dropped to `0.3–7.9 ms`, leaving Stage 2 (per-byte bitmask emission via scalar `dstep[(s<<8)|b]`) as the sole bottleneck (`~1.6–1.8 GB/s`). In v0.6, `kr_hqm_autoblober.py` adds three **100% automatic, zero-hint algebraic Stage-2 synthesizers** (`detect_stage2_accelerator` + `synthesize_nibble_lut`) that prove equivalence over all $N_Q \times 256$ transitions and guard every speculative 64-byte SIMD block with a 2-cycle exact fail-closed scalar fallback:

1. **`STAGE2_PCLMUL_ESC_PARITY` (Auto-discovered on RFC 8259 JSON, `4` states):**
   - Automatically detects the universal 1-step escape state (`q_esc = 3`), single escape byte (`0x5C`), single quote toggle (`0x22`), and 6 structural emit bytes (`{ } [ ] : ,` synthesized into an exact 3-bit 2-nibble `VPSHUFB` LUT).
   - Emits 64-byte AVX2 byte classification + exact 64-bit SWAR odd-escape-run carry (`compute_escaped_64`, verified across 200,000 fuzz & edge cases) + hardware **`PCLMULQDQ`** prefix-XOR + exact 2-cycle guard `(m_esc & ~in_before) != 0` falling back to exact `dstep` on any malformed outside-string backslash.
   - **Result:** 64 MiB JSON structural bitmask emission jumped from `42.87 ms` (`1.57 GB/s`) $\to$ **`3.06 ms` (`21.90 GB/s` — `14.0x` speedup over v0.5, `41.69x` vs. idiomatic serial C, `69.41x` vs. serial DFA C!)**.
2. **`STAGE2_PCLMUL_QUOTE_PARITY` (Auto-discovered on RFC 4180 CSV, `5` states):**
   - Automatically detects the 2-cycle quote parity pair (`q_in = 2 <-> q_close = 0`) on `0x22`, valid open-delimiter source bytes `{0x0A, 0x22, 0x2C}`, and emit byte `0x0A`.
   - Emits 64-byte AVX2 classification + **`PCLMULQDQ`** prefix-XOR + exact 2-cycle guard `(m_open_q & ~m_valid_open) != 0` falling back to exact `dstep` on any malformed mid-field unquoted quote.
   - **Result:** 64 MiB CSV quoted-row bitmask indexing jumped from `38.61 ms` (`1.74 GB/s`) $\to$ **`3.01 ms` (`22.29 GB/s` — `12.8x` speedup over v0.5, `33.77x` vs. idiomatic serial C, `71.57x` vs. serial DFA C!)**.
3. **`STAGE2_AVX2_TRIGGER_SKIP` (Auto-discovered on 43-state Compiled Multi-Pattern Log Regex DFA):**
   - Automatically detects hub state `q_hub = 0` with only 3 non-self-loop trigger bytes (`{'/', 'l', 's'}`), skipping 64-byte blocks with zero triggers in ~8 AVX2 instructions and jumping directly to active triggers via `__builtin_ctzll`.
   - **Result:** 64 MiB multi-pattern streaming regex jumped from `42.64 ms` (`1.57 GB/s`) $\to$ **`14.45 ms` (`4.64 GB/s` — `14.91x` vs. serial DFA C, `~55.9x` vs. Python `re`!)**.

---

## 2. Live Verified 8-Workload v0.6 Scorecard (64 MiB Corpora, 8 Cores)

| ID & Real-World Workload | Stage-1 Tier + Auto Stage-2 Accelerator | KR-HQM v0.6 Time & Throughput | Speedup vs. Idiomatic Serial C | Speedup vs. Minimal DFA C | Speedup vs. v0.5 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **R1: RFC 3629 UTF-8 Validator** (64 MiB) | `TIER1A_PSHUFB_16` (Stage-1 pure) | **`4.59 ms` (`14.61 GB/s`)** | **`12.07x`** (`25.75x` vs Py) | **`42.77x`** | `1.73x` |
| **R2: RFC 4180 CSV Row Bitmask** (64 MiB) | `PSHUFB_16` + **`STAGE2_PCLMUL_QUOTE_PARITY`** | **`3.01 ms` (`22.29 GB/s`)** | **`33.77x`** | **`71.57x`** | **`12.83x`** |
| **R3: RFC 8259 JSON Lexer Bitmask** (64 MiB) | `PSHUFB_16` + **`STAGE2_PCLMUL_ESC_PARITY`** | **`3.06 ms` (`21.90 GB/s`)** | **`41.69x`** | **`69.41x`** | **`14.01x`** |
| **R4: RFC 9112 HTTP/1.1 Framer** (64 MiB) | `TIER1A_AVX2_32` + `SCALAR_DSTEP` | **`33.77 ms` (`1.99 GB/s`)** | **`2.19x`** | **`6.32x`** | `1.76x` |
| **R5: Compiled Multi-Pattern Regex** (64 MiB) | `AVX2_64` + **`STAGE2_AVX2_TRIGGER_SKIP`** | **`14.45 ms` (`4.64 GB/s`)** | **`~55.9x`** vs Py `re` | **`14.91x`** | **`2.95x`** |
| **R6: RFC 793 TCP + $I^*$ Audit** (16M events) | `TIER1W_WREATH_12x120` (blind `67.1 ms`) | **`4.96 ms` fin / `10.58 ms` full** | N/A | **`11.49x` / `5.39x`** | `2.10x` |
| **R7: Pushdown Boundary** (64 vs 200 st) | `AVX2_64` (`4.00 GB/s`, `11.72x`) vs `REFUSED` | Honest CFG wall | N/A | **`11.72x`** (bounded) | `2.41x` |
| **R8: Nonlinear S-Box Mixer** (`256 -> 96` st) | `TIER4_PASSTHROUGH_REFUSED` (`16.6 ms`) | Honest crypto refusal | N/A | Zero regression | Exact |

---

## 3. Adversarial Guard Torture & Regression Verification (100% Bit-Exact `memcmp`)

All 12 adversarial edge-case and 1 MiB dense-chaos torture workloads passed `memcmp == 0` against the exact scalar DFA bitmask:
- **JSON (5 cases):** `\"` outside strings (`6,000 B`), 63/64/65-backslash runs straddling 64B boundaries, escapes at byte 63, outside-string `\` at byte 63, and **1 MiB dense random `"{}[]:,\ab\n` chaos** (`276,166` exact structs).
- **CSV (4 cases):** mid-field unquoted quotes, `"""` runs straddling 64B boundaries, mid-field quotes on byte 0 and byte 63, and **1 MiB dense random `",\nab` chaos** (`139,588` exact rows).
- **Regex (3 cases):** dense overlapping prefixes (`15,000` matches), 64B-straddling matches (`1,000` matches), and **1 MiB dense random log-alphabet noise**.
- **v0.4 7-Workload Regression Suite:** `7/7` PASS (`W1: 36.02x`, `W2: 32.64x`, `W3: 14.02x`, `W4: 8.15x`, `W5: 14.45x`, `W6` & `W7` honest refusals).
