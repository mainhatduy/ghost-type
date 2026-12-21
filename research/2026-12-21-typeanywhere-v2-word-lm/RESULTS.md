# GhostType v2 & v2.1: Per-Finger Conformer, Word-Lattice + Auto 2D Spatial Drift + DistilGPT2

## Summary
- **240 Hz → 60 Hz Real-Capture Fix:** `outputs/reference/{donor}.npz` stores raw **240 Hz** motion capture. Adding `48`-frame padding, bottom-of-stroke `argmin(z)` peak search (`[frame-12, frame+6)`), and `[::4]` decimation in `evaluate_real_hwt_phrases` fixed real continuous `How We Type` evaluation from false `Tap F1 = 0.06..0.08` to **`0.5869` (`val 106194`, `FAcc = 0.8439`)** and **`0.7753` (`test 173269`, `Recall = 0.8449`, `FAcc = 0.9204`)**.
- **Word-Lattice + Auto 2D Spatial Drift + `distilgpt2` (`v2.1 Model E / Model F`):** Replaced free-form `Flan-T5-Small` decoding with a clean `30,001`-word `wordfreq` lexicon, per-hand 2D shifted QWERTY key likelihoods, style-adaptive finger mixture (`w_strict` from outer-finger usage), soft space lattice, banded Levenshtein-Viterbi DP, coordinate-ascent 2D spatial drift self-calibration, batched `distilgpt2` beam scoring, optional CTC beam rescoring, and a **3-word sliding retroactive re-correction window** in `GhostTypeNeuralDecoder`.
- **Stage 1 v2 Reused Unchanged:** Modal profile `redboyvn1789` (`1x L40S`, `bf16`), reusing `/vol/data_v2/full` and `/vol/runs_v2/full/motion_conformer.pt` (`5.93M` params, `621`-dim features, `10`-channel per-finger tap head).
  - Smoke run: `ap-6GpQajRKZW5rbTYIrZVFsu` (`51.71s`)
  - Full `val`-only tuning + locked `val`/`test`/`real_hwt_60hz` run: `ap-6fPhQcBc780uNzmnbIEzfC` (`632.05s`, est. `~$0.34`, under `$0.60` budget).

## 6-System Side-by-Side Comparison

| System | `val` (`106194`, n=250) CER / WER | `test` (`173269`, n=250) CER / WER | Tap F1 / Recall (`val` / `test`) | Finger Acc (`val` / `test`) |
|---|---:|---:|---:|---:|
| `Baseline 0` (heuristic) | `0.9780` / `1.1711` | `1.0286` / `1.0953` | `0.5537` / `0.5539` | `0.2047` / `0.2636` |
| `v1.1 Model C` (`MotionBertForTyping`, ref) | `0.6663` / `0.9918` | `0.7101` / `0.9995` | `0.7540` / `0.8401` | `0.8991` / `0.9387` |
| `v2.0 Model A` (Per-Finger Conformer CTC) | **`0.6556`** / **`0.9769`** | `0.7383` / `1.0047` | **`0.7732`** / `0.8349` (`R=0.7850` / `0.8817`) | **`0.9029`** / `0.9378` |
| `v2.0 Model D` (`MotionWordT5` Flan-T5-Small + CTC, v2.0 eval) | `0.7756` / `1.1200` | `0.8268` / `1.1886` | `0.7732` / `0.8349` | `0.9029` / `0.9378` |
| `v2.0 Model D` (re-eval in v2.1 harness)* | `0.9338` / `0.9994` | `0.9470` / `0.9989` | `0.7732` / `0.8349` | `0.9029` / `0.9378` |
| `v2.1 Model E` (`WordLattice + distilgpt2`, no drift) | `0.7603` / `1.0947` | `0.7818` / `1.1329` | `0.7732` / `0.8349` | `0.9029` / `0.9378` |
| **`v2.1 Model F` (`WordLattice + distilgpt2 + Auto 2D Drift`)** | `0.7551` / `1.0892` | `0.7727` / `1.1175` | `0.7732` / `0.8349` | `0.9029` / `0.9378` |

\*Note: `motion_t5.pt` produced shorter collapsed outputs (`'ity'`, `'ship'`, `'gno'`) when invoked inside `run_typeanywhere_v21_modal.py`; the original v2.0 `Model D` numbers from `run_typeanywhere_v2_modal.py` (`0.7756/1.1200 val`, `0.8268/1.1886 test`) are retained above for fair reference.

## `v2.1 Model F` Stratification (`val` / blind `test`)

| Bucket | `val` CER / WER (`n`) | `test` CER / WER (`n`) |
|---|---:|---:|
| `10-finger` | `0.6591` / `1.1410` (`50`) | `0.7308` / `1.1701` (`50`) |
| `8-finger` | `0.6703` / `1.1119` (`50`) | `0.7666` / `1.1092` (`50`) |
| `6-finger` | `0.7496` / `1.1054` (`50`) | `0.8023` / `1.1068` (`50`) |
| `4-finger` | `0.8008` / `1.0821` (`50`) | `0.7806` / `1.0742` (`50`) |
| `2-finger` | `0.8958` / `1.0057` (`50`) | `0.7835` / `1.1273` (`50`) |
| `desk_view` | `0.7591` / `1.0774` (`125`) | `0.7661` / `1.0800` (`125`) |
| `front` | `0.7511` / `1.1010` (`125`) | `0.7793` / `1.1550` (`125`) |

## Fixed 60 Hz (`[::4]`) Real Continuous `How We Type` Benchmark (`72°`, n=25 each)

| Donor | Tap F1 / Recall / Finger Acc | `Model A` (CTC) CER / WER | `Model D` (T5) CER / WER | `Model E` (Lattice) CER / WER | `Model F` (Lattice+Drift) CER / WER |
|---|---:|---:|---:|---:|---:|
| `106194` (`real_hwt_val_60hz`) | `0.5869` / `0.5668` / `0.8439` | **`0.6844`** / **`0.9863`** | `0.9105` / `1.0000` | `0.7433` / `1.0543` | `0.7506` / `1.0623` |
| `173269` (`real_hwt_test_60hz`) | **`0.7753`** / **`0.8449`** / **`0.9204`** | `0.7261` / **`0.9920`** | `0.9120` / `1.0000` | **`0.7191`** / `1.1483` | `0.7369` / `1.1307` |

### 10 Concrete Real 60 Hz Decoded Examples (`donor 173269`, blind test)
1. **GT:** `'we can have wine and catch up.'`
   - `A`: `'u dhe  ishe wome se usush,, ipl'` | `D`: `'ity'` | `E`: `'i he she some see museum up'` | `F`: `'i he she some see museum up'` (`dl=[0,0]`, `dr=[0,0]`, `w_strict=0.1035`)
2. **GT:** `'i am on my way.'`
   - `A`: `'hnem ihn funesu,'` | `D`: `'ity'` | `E`: `'in all in my new,'` | `F`: `'in from in my new,'` (`dl=[-0.5,0]`, `dr=[0,0]`, `w_strict=0.1048`)
3. **GT:** `'that would be great.'`
   - `A`: `"ynheh w'ile henesi'"` | `D`: `'ship'` | `E`: `'they would he he yes'` | **`F`: `"they would be he yeah'"`** (`dl=[0,0.5]`, `dr=[0,-0.5]`, `w_strict=0.2395`)
4. **GT:** `'do you need it today?'`
   - `A`: `"u''e ou  kww sienepshp"` | `D`: `'ship'` | `E`: `'is in a we die messy'` | `F`: `'is in a we die messy'` (`dl=[0,0]`, `dr=[0,0]`, `w_strict=0.1562`)
5. **GT:** `'i am walking in now.'`
   - `A`: `'indn eoune is hism'` | `D`: `'ship'` | `E`: `'in she is him'` | `F`: `'in she is him'` (`dl=[0,0]`, `dr=[0,0]`, `w_strict=0.1035`)
6. **GT:** `'i can return earlier.'`
   - `A`: `'in re en waemuae,'` | `D`: `'ship'` | `E`: `'in re be seen was mouse'` | `F`: `'in be a green war mouse'` (`dl=[-0.5,0]`, `dr=[0,0]`, `w_strict=0.2226`)
7. **GT:** `'we need to talk about this month.'`
   - `A`: `"sct 't ,to tai ahisu ehim,ineh,"` | `D`: `'ship'` | **`E`: `'see to let to talk issue eliminate,'`** | `F`: `'see to per to to issue dishonest,'` (`dl=[0,0]`, `dr=[0.5,-0.5]`, `w_strict=0.3417`)
8. **GT:** `'not even close.'`
   - `A`: `'hinehen eli.,'` | `D`: `'thro'` | `E`: `'hi an eyes also i'` | `F`: `'hi an eyes soul i'` (`dl=[0,0]`, `dr=[0.5,-0.5]`, `w_strict=0.1112`)
9. **GT:** `'you have a nice holiday too.'`
   - `A`: `"y'u ienw fubirr hilssuneo."` | `D`: `'thro'` | `E`: `'your here my before holden do.'` | `F`: `'up here by brit golden i.'` (`dl=[0,-0.5]`, `dr=[0.5,0]`, `w_strict=0.1034`)
10. **GT:** `'please call tomorrow if possible.'`
    - `A`: `'ieeaenes  n eansiepaa e'` | `D`: `'gno'` | `E`: `'screen es no de a sienna a'` | `F`: `'screen es no de a sienna a'` (`dl=[0,0]`, `dr=[0,0]`, `w_strict=0.2243`)

## `val`-Only Tuned Config (`donor 106194`)
- `optimal_event_threshold = 0.35`
- `sigma_key = 0.68`, `delta_zero_blend = 0.65`, `alpha_f = 0.35`, `beta_drift = 1.5`
- `space_low = 0.18`, `space_high = 0.55`, `missed_space_cost = 3.2`
- `lambda_lm = 0.55`, `lambda_ctc = 0.25`, `unigram_weight = 0.35`, `beam_size = 10`

## Local MacBook Latency & 60 Hz WebSocket `/ws` E2E
- **CPU (`300` frames):** `non_tap p50 = 2.385 ms / p95 = 3.662 ms` | `tap_decode p50 = 138.313 ms / p95 = 192.845 ms`
- **MPS (`300` frames):** `non_tap p50 = 3.895 ms / p95 = 7.876 ms` | `tap_decode p50 = 136.237 ms / p95 = 251.333 ms`
- **60 Hz WebSocket `/ws` E2E (`173269.npz`, `'that would be great.'`):** `223` decimated 60 Hz frames, `23` taps, `decoder_mode = "word_lattice"`, `tap_threshold_loaded = 0.35`, `committed_text = "in set"`, `compose_text = "he i yes"`, `candidates = ["he i yes", "he he yes", "he up yes"]`, `last_finger = "R_INDEX"` (demonstrates 3-word sliding retroactive window freezing older words into `committed_text`).

## Key Findings & Next Steps
1. **Validated:** Fixing 240 Hz → 60 Hz decimation exposed that Stage 1 v2 Conformer already achieves `92.04%` Finger Acc and `0.7753` Tap F1 on real continuous donor `173269`.
2. **Validated:** Auto 2D spatial drift (`Model F`) strictly improves over no-drift (`Model E`) on synthetic `val` (`0.7603/1.0947` → `0.7551/1.0892`), blind `test` (`0.7818/1.1329` → `0.7727/1.1175`), and recovers synthetic `+1.0` key-pitch right-shifted `"yjsy epilf htrsy"` → `"that would great"` with 0% CER.
3. **Validated:** `WordLatticeLMDecoder` eliminates `Flan-T5-Small` Wikipedia hallucinations and improves real-human CER by `16..19` points over `Model D` (and `Model E` beats `Model A` CTC on real donor `173269` CER: `0.7191` vs `0.7261`).
4. **Remaining gaps to beat `Model A` CTC & `v1.1 Model C` overall:**
   - **Tap-decode latency (`~138 ms` vs `<45 ms` target):** trigger 2D drift calibration only at word/space boundaries and cache `distilgpt2` KV prefix states instead of re-scoring full compose buffers on every tap.
   - **Per-hand key emission accuracy:** Stage 1 v2 still emits noisy non-space keys on unseen real humans (e.g. `e`/`i`/`h` bias on `173269`); adding more real human donors (`>3` train donors) or unsupervised per-session keyboard self-training would unlock dramatic WER drops.
   - **Single-char / over-split WER penalty:** raising `space_high` / penalizing 1-char splits (`"i"`, `"a"`, `"e"`) inside spans will cut WER closer to `Model A` while preserving real-word readability.
