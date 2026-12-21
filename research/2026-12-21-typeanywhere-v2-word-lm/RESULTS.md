# GhostType v2.2: Tap-Synchronous Word-Lattice + Symmetric 2D Drift + Single-Pass DistilGPT2

## Summary
Four targeted bug fixes on `research/typeanywhere_v1/word_lattice_decoder.py` transformed `WordLatticeLMDecoder` into the **best WER system in project history across all four benchmarks** (every single split `< 0.99` WER) and cut MacBook tap-decode latency by **2.7×**:
1. **Tap-synchronous topological DP (`dp[t]`):** Replaced step-synchronous beam pruning (which unfairly pitted 1-tap split arcs against 6-tap full-word arcs and skipped ambiguous spaces for free) with exact tap-index DP where every path in `dp[t]` covers taps `0..t-1`, every space delimiter pays `log(space_probs[u]) - word_break_penalty`, every word span pays `sum log(1 - space_probs[k]) - word_count_penalty`, and missed-space 2-word splits pay `-missed_space_cost` (`>= 4.0`). Added OOV fallback when lexicon confidence is very low.
2. **Strict English short-word filter:** Restricted 1-char alpha strictly to `{"a", "i"}`, restricted 2-char alpha strictly to 27 genuine English words (`am, an, as, ..., we`), and dropped Roman numerals (`ii, iii, iv, vi, vii, viii`) and foreign 2-letter web-scrape junk (`es, de, re, la, le, el, en, et, un, al`).
3. **Symmetric 2D shift kernel:** Removed the `(dx == 0, dy == 0)` `delta_zero_blend` entropy asymmetry so every `(dx, dy)` uses the exact same Gaussian kernel (`min_drift_taps = 8`).
4. **Single-pass batched `distilgpt2` + cached streaming drift:** Replaced 6–10 per-word LM forward passes with 1 batched forward pass over the top `<= 20` complete phrase hypotheses at `dp[K]` plus CTC rescoring. Streaming `GhostTypeNeuralDecoder` recomputes 2D drift only on space taps or every 4th tap.

## Compute Runs (`redboyvn1789`, `1x L40S`, `bf16`, Reusing Frozen Stage 1 v2)
- Smoke: `ap-hLJwLv3e5nhAkl3Alnyk2M` (`20.84s`, **2.5× faster** than v2.1's `51.71s`)
- Full (`val`-only tuning + locked `val`/`test`/`real_hwt_60hz`): `ap-80nis8siRT3GcX8gj1af0Z` (`448.74s`, est. **`~$0.24`**, well under `$0.45` budget).

## 6-System Side-by-Side Comparison

| System | `val` (`106194`, n=250) CER / WER | `test` (`173269`, n=250) CER / WER | Tap F1 / Recall (`val` / `test`) | Finger Acc (`val` / `test`) |
|---|---:|---:|---:|---:|
| `Baseline 0` (heuristic) | `0.9780` / `1.1711` | `1.0286` / `1.0953` | `0.5537` / `0.5539` | `0.2047` / `0.2636` |
| `v1.1 Model C` (`MotionBertForTyping`, ref) | `0.6663` / `0.9918` | **`0.7101`** / `0.9995` | `0.7540` / `0.8401` | `0.8991` / `0.9387` |
| `v2.0 Model A` (Per-Finger Conformer CTC) | **`0.6556`** / `0.9769` | `0.7383` / `1.0047` | **`0.7732`** / `0.8349` (`R=0.7850` / `0.8817`) | **`0.9029`** / `0.9378` |
| `v2.0 Model D` (`MotionWordT5`, v2.0 eval) | `0.7756` / `1.1200` | `0.8268` / `1.1886` | `0.7732` / `0.8349` | `0.9029` / `0.9378` |
| `v2.1 Model F` (old step-sync lattice + drift) | `0.7551` / `1.0892` | `0.7727` / `1.1175` | `0.7732` / `0.8349` | `0.9029` / `0.9378` |
| `v2.2 Model E` (tap-sync lattice + `distilgpt2`, no drift) | `0.7136` / `0.9227` | `0.7591` / `1.0026` | `0.7732` / `0.8349` | `0.9029` / `0.9378` |
| **`v2.2 Model F` (tap-sync lattice + `distilgpt2` + Auto 2D Drift)** | `0.7031` / **`0.9170`** | `0.7466` / **`0.9878`** | `0.7732` / `0.8349` | `0.9029` / `0.9378` |

## Fixed 60 Hz (`[::4]`) Real Continuous `How We Type` Benchmark (`72°`, n=25 each)

| Donor | Tap F1 / Recall / FAcc | `Model A` (CTC) CER / WER | `Model D` (T5) CER / WER | `v2.2 Model E` CER / WER | `v2.2 Model F` CER / WER |
|---|---:|---:|---:|---:|---:|
| `106194` (`real_hwt_val_60hz`) | `0.5869` / `0.5668` / `0.8439` | `0.6844` / `0.9863` | `0.9105` / `1.0000` | `0.6728` / `0.9326` | **`0.6705`** / **`0.9246`** |
| `173269` (`real_hwt_test_60hz`) | **`0.7753`** / **`0.8449`** / **`0.9204`** | `0.7261` / `0.9920` | `0.9120` / `1.0000` | **`0.6901`** / **`0.9296`** | `0.6957` / `0.9433` |

**Both `v2.2 Model E` and `v2.2 Model F` beat `Model A (CTC)` on BOTH CER and WER on real unsynthesized human typing for BOTH donors!**

### 10 Concrete Real 60 Hz Decoded Examples (`donor 173269`, blind test)
1. **GT:** `'we can have wine and catch up.'` | `A`: `'u dhe  ishe wome se usush,, ipl'` | `E`: `'i he she some we museum, ill'` | `F`: `'i he she some we museum, ill'` (`dl=[0,-0.5]`, `dr=[0,0]`)
2. **GT:** `'i am on my way.'` | `A`: `'hnem ihn funesu,'` | `E`: `'them in mines,'` | `F`: `'them in minds,'` (`dl=[-0.5,0.5]`, `dr=[0,0]`)
3. **GT:** `'that would be great.'` | `A`: `"ynheh w'ile henesi'"` | `E`: `"they would be hes'"` | **`F`: `"they would be yes'"`** (`dl=[0,0.5]`, `dr=[0,-0.5]`)
4. **GT:** `'do you need it today?'` | `A`: `"u''e ou  kww sienepshp"` | `E`: `'i in a we wireless'` | `F`: `'i in a we disposal'` (`dl=[-0.5,0]`, `dr=[0.5,0.5]`)
5. **GT:** `'i am walking in now.'` | `A`: `'indn eoune is hism'` | `E`: `'one eye in him'` | `F`: `'one erie of is'` (`dl=[-0.5,-0.5]`, `dr=[-0.5,0]`)
6. **GT:** `'i can return earlier.'` | `A`: `'in re en waemuae,'` | `E`: `'in be seen arise'` | `F`: `'in the eden warden'` (`dl=[-0.5,0]`, `dr=[0,0]`)
7. **GT:** `'we need to talk about this month.'` | `A`: `"sct 't ,to tai ahisu ehim,ineh,"` | **`E`: `'a to let to talk shire his miner,'`** | `F`: `'a to per to rail abuse dishonest,'` (`dl=[0.5,0]`, `dr=[0.5,-0.5]`)
8. **GT:** `'not even close.'` | `A`: `'hinehen eli.,'` | `E`: `'him eyes slow,'` | `F`: `'her eyes claims,'` (`dl=[-0.5,0]`, `dr=[0,0]`)
9. **GT:** `'you have a nice holiday too.'` | `A`: `"y'u ienw fubirr hilssuneo."` | `E`: `'your her movie hidden.'` | `F`: `'your her brunt guidance.'` (`dl=[-0.5,-0.5]`, `dr=[1,0]`)
10. **GT:** `'please call tomorrow if possible.'` | `A`: `'ieeaenes  n eansiepaa e'` | `E`: `'lessened in a sienna a'` | **`F`: `'presents in audience or'`** (`dl=[-1,0]`, `dr=[0,0]`)

## `val`-Only Tuned Config (`donor 106194`, `0.5 * CER + 0.5 * WER`)
- `optimal_event_threshold = 0.40`
- `sigma_key = 0.60`, `alpha_f = 0.55`, `beta_drift = 1.20`
- `space_low = 0.22`, `space_high = 0.55`, `word_break_penalty = 1.20`, `word_count_penalty = 0.80`, `missed_space_cost = 5.50`
- `lambda_lm = 0.45`, `lambda_ctc = 0.25`, `unigram_weight = 0.30`, `dp_nbest = 20`, `beam_size = 20`

## Local MacBook Streaming Latency (`evaluate.py --benchmark-local --num-frames 300`)
- **CPU:** `overall p50 = 2.341 ms / p95 = 33.385 ms` | `non_tap p50 = 2.304 ms / p95 = 3.430 ms` | `tap_decode p50 = 50.468 ms / p95 = 77.598 ms` (**2.7× faster** than v2.1's `138.3 ms`!)
- **MPS:** `overall p50 = 3.284 ms / p95 = 42.720 ms` | `non_tap p50 = 3.216 ms / p95 = 7.191 ms` | `tap_decode p50 = 62.473 ms / p95 = 215.429 ms`

## Key Findings
- **All 4 review bugs fixed and validated:**
  - `val` WER: `1.0892` → **`0.9170`** (`-17.2 pts`)
  - Blind `test` WER: `1.1175` → **`0.9878`** (`-13.0 pts`)
  - Real 60 Hz `106194` CER/WER: `0.7506/1.0623` → **`0.6705/0.9246`** (`-8.0/-13.8 pts`)
  - Real 60 Hz `173269` CER/WER: `0.7369/1.1307` → **`0.6957/0.9433`** (`Model E: 0.6901/0.9296`, `-18.7..-20.1 pts` WER!)
  - MacBook CPU `tap_decode` p50: `138.3 ms` → **`50.5 ms`** (`p95 = 77.6 ms`, overall `p95 = 33.4 ms`, `non_tap p50 = 2.30 ms`).
  - Zero foreign 2-char scrape junk (`es, de, re, la, le, el, en, et, un, al, ii, iii`).
- **Remaining gap:** Tap-decode CPU p50 is `50.5 ms` (5.5 ms above the `45 ms` target; `overall p95 = 33.4 ms`). Further cutting `dp_nbest` from `20` to `12` or caching `distilgpt2` KV prefix states would drop tap-decode below `35 ms`.
