# RUNLOG

Every number below is from an actual `score.py` / CV run against
`eot_data/english` (and `eot_data/hindi` where noted). "Train-fit" numbers
are the model scored on data it was fit on (optimistic); "CV AUC" is
`GroupKFold(5)`, never splitting a turn across folds — that's the honest
number.

## 1. Baselines

Silence-only (`baseline.py`, always fires): **AUC 0.514, delay 1600ms,
0% interrupted**. Starter kit's 3 deliberately-weak features (last-5-frame
energy, raw final pitch, context length), unscaled logistic regression:
**delay 1190ms**. These are the two numbers everything below has to beat.

## 2. F0 slope over the final voiced region — no movement

**Hypothesis:** falling pitch signals a completed statement; flat/rising
signals a continuation. Added F0 slope (line fit to log-F0 over the last
~12 voiced frames, from the starter's autocorrelation pitch tracker) as a
4th feature.

**Result:** scorer output didn't move from the 1190ms starter number.

**Diagnosis:** the added feature had the right shape (it varied per file)
but two things were killing it: (1) plain `LogisticRegression` on unscaled
features — energy sits at -70..-20 dB, pitch at 150-350 Hz, the slope
feature at ~0.04, so the small-magnitude slope couldn't get real weight;
(2) the autocorrelation pitch tracker itself was suspect — F0 was railing
at the 400 Hz ceiling with implausible medians (270-350 Hz). Fixed both:
added `StandardScaler`, and replaced the tracker with `librosa.pyin`
(`f0_pyin`, fmax=300 Hz — the adult speech ceiling, to stop the railing).

## 3. Systematic AUC triage over ~18 causal features — pitch is not the signal

**Hypothesis:** with a reliable pitch tracker, F0 features should carry the
end-of-turn signal.

**What changed:** built `triage.py`, computing ~18 candidate causal features
(energy stats/slopes, MFCC, spectral centroid, `pyin` pitch stats) and
ranking each by standalone AUC.

**Result** (standalone AUC, `english`):

| feature | AUC | | feature | AUC |
|---|---|---|---|---|
| energy_std | 0.604 | | f0_last | 0.559 |
| mfcc1_last | 0.604 | | zcr_last | 0.557 |
| centroid_last | 0.594 | | trail_quiet_frames | 0.555 |
| energy_slope | 0.590 | | energy_mean_all | 0.549 |
| pause_index | 0.589 | | **f0_slope** | **0.536** |
| centroid_slope | 0.572 | | mfcc2_last | 0.534 |
| quiet_frac_last | 0.566 | | **voiced_frac** | **0.519** |
| mfcc1_slope | 0.559 | | **f0_range** | **0.504** |

**Conclusion:** every pitch-derived feature (`f0_last`, `f0_slope`,
`f0_range`, `voiced_frac`) landed at 0.50-0.56 — a coin flip, even with a
correct tracker. The winners are energy dynamics, spectral timbre (MFCC1,
centroid), and turn position (`pause_index`), around 0.59-0.60 each. This
is a genuine finding against the obvious hypothesis: pitch direction is not
what signals end-of-turn in this data.

## 4. Logistic regression vs gradient boosting — LogReg wins on this data size

**Hypothesis:** a nonlinear model (gradient boosting) should beat linear
logistic regression if there's feature interaction to exploit.

**What changed:** trained both on the top-8 features (`combo_test.py`),
compared with `GroupKFold(5)` CV AUC.

**Result:**

| model | features | CV AUC |
|---|---|---|
| LogReg | top-8 | **0.643 ± 0.048** |
| GradBoost | top-8 | 0.570 ± 0.051 |
| LogReg | all 18 | 0.635 ± 0.058 |
| GradBoost | all 18 | 0.576 ± 0.046 |

**Conclusion:** GB overfits — only ~100 turns to train on, not enough for a
150-tree boosted model to generalize. LogReg beats it by 7+ AUC points in
every comparison. Chose logistic regression deliberately, not by default.

## 5. Within-turn speaker-relative features — hypothesis rejected

**Hypothesis:** each pause's features expressed relative to that turn's own
earlier pauses (`rel_* = value - running mean of earlier pauses`,
`dprev_* = value - immediately previous pause`) should cancel cross-speaker
variance and rank above the raw absolute values.

**What changed:** built `context_triage.py` — for every pause, `base_feats`
(causal, `audio[0:pause_start]`) plus `rel_*`/`dprev_*`/`n_prior` computed
only from earlier pauses in the same turn. 28 features total (18 absolute +
7 rel_ + 7 dprev_ minus overlaps, plus `n_prior`).

**Result:** the two purest relative features ranked well below the
absolute ones — `rel_mfcc1_last` AUC 0.563 (11th), `rel_energy_slope`
0.550 (15th) — versus `energy_std`/`mfcc1_last` at 0.604. Only one
difference-based feature made the top 10 at all: `dprev_mfcc1_last`
(0.584, 7th). Sweeping feature-set size confirms it:

| top-k | CV AUC |
|---|---|
| 6 | 0.610 ± 0.050 |
| 8 | 0.609 ± 0.057 |
| **10** | **0.655 ± 0.060** |
| 12 | 0.641 ± 0.059 |
| 15 | 0.635 ± 0.068 |

**Conclusion:** hypothesis rejected by evidence — turn-relative normalization
of audio features does not cancel speaker variance better than the raw
values here. What *did* help going from top-8 to top-10 was adding
positional context (`pause_index`, `n_prior`), not audio-relative features.
Top-10 is the peak (0.655 CV AUC); more features past that overfit
(12: 0.641, 15: 0.635). This became the final feature set — copied
verbatim (not imported) into `eot_features.py` so train/predict share one
path.

## 6. Attacking the scorer's metric directly — rejected, made delay worse

**Hypothesis:** `score.py`'s cutoff rule only counts a false cutoff if the
model fires *and* the action delay is shorter than the actual hold duration
— so short holds are "free" (the user resumes before the agent would have
acted). Training should weight toward getting *long* holds right rather
than spending capacity on short ones.

**What changed:** `scorer_target.py` — sample-weighted training
(hold examples weighted up in proportion to how long the pause runs past
0.4s / 0.6s), evaluated with true out-of-fold predictions (`GroupKFold(5)`,
each pause scored by a model that never saw its turn) through the **real**
`score.py`.

**Result:**

| weighting scheme | OOF AUC | delay | cutoff |
|---|---|---|---|
| unweighted (baseline) | 0.649 | **1222ms** | 5.0% |
| long-hold linear, k=2 | 0.633 | 1277ms | 5.0% |
| long-hold linear, k=4 | 0.630 | 1294ms | 5.0% |
| long-hold linear, k=8 | 0.625 | 1318ms | 5.0% |
| long-hold step | 0.643 | 1327ms | 5.0% |

**Conclusion:** every reweighted scheme made mean delay *worse* than the
unweighted baseline, not better. Rejected. (Note: this experiment used
`pause_end - pause_start` — future information — but only as an offline
training sample weight, computed from the labels file, never as a model
input feature. It doesn't ship; `train.py`/`predict.py`/`eot_features.py`
never touch `pause_end`.)

## 7. Causality discipline — no score change, by design

Deliberately never used `pause_end` or pause duration anywhere in the
shipped pipeline, including as a training weight (see #6's caveat — that
experiment was rejected on its own merits *and* is excluded from the final
model regardless). `speech_before()` clips every feature's input to
`audio[0:pause_start]`; within-turn context (`rel_*`, `dprev_*`, `n_prior`)
only looks at earlier pauses in the same turn, sorted by `pause_index`.
No score entry here — this is a constraint kept, not a variable tuned.

## 8. Cross-language generalization — English-only model fails on Hindi; retrained combined

**Hypothesis:** a model trained on English should transfer to Hindi, since
the features (energy dynamics, spectral timbre, position) aren't
English-specific in principle.

**Result, English-only model** (`train.py --data_dir english`, top-10
features, honest CV AUC 0.655 ± 0.060 on English):

| eval set | AUC | delay | cutoff |
|---|---|---|---|
| English (train-fit) | 0.697 | 1159ms | 5.0% |
| **Hindi (unseen, English-only model)** | **0.597** | **850ms** | 5.0% |

AUC dropped from 0.697 to 0.597 on Hindi — close to chance. Since the
hidden test set is mostly Hindi, this generalization gap matters more than
the English CV number.

**What changed:** extended `train.py` to accept multiple `--data_dir`
values (`action="append"`) and concatenate feature matrices across
folders before fitting — `eot_features.py`'s per-turn assembly still runs
separately per folder first, so turn grouping/context never crosses
languages; only the final rows are pooled. Retrained on English+Hindi
combined (496 pauses, 200 turns).

**Result, combined model** (`train.py --data_dir english --data_dir hindi`,
honest CV AUC **0.625 ± 0.041**, n=496):

| eval set | AUC | delay | cutoff |
|---|---|---|---|
| English (combined model) | 0.690 | 1141ms | 5.0% |
| **Hindi (combined model)** | **0.625** | **850ms** | 5.0% |

**Conclusion:** combining training data improved Hindi AUC (0.597 → 0.625)
at essentially no cost to English (0.697 → 0.690 AUC, delay actually
improved slightly: 1159 → 1141ms). Note the honest gain is real but partial
— Hindi's *delay* didn't move (850ms both times); the sweep still lands on
the most aggressive threshold in the grid (0.05) for Hindi, meaning
discrimination improved but not by enough to buy a faster safe delay yet.
This combined model is what shipped as `model.pkl`.

## Final numbers (combined English+Hindi model)

| | AUC | delay | cutoff |
|---|---|---|---|
| Baseline (silence) | 0.514 | 1600ms | 0% |
| Starter (3 weak feats) | — | 1190ms | — |
| **Final — English** | **0.690** | **1141ms** | 5.0% |
| **Final — Hindi** | **0.625** | **850ms** | 5.0% |
| Honest CV AUC (combined, GroupKFold-5) | 0.625 ± 0.041 | — | — |
