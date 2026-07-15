# NOTES

The model uses energy dynamics (level, slope, and short-window decay into
the pause), spectral timbre of the last sound (MFCC1, spectral centroid,
and their slopes), and turn position (`pause_index`, `n_prior`) — not
pitch. Systematic AUC triage over ~18 causal features put every
pitch-derived feature at 0.50-0.56 AUC (coin flip), even after fixing a
broken autocorrelation pitch tracker with `librosa.pyin`, so the intuitive
"falling pitch = statement end" hypothesis was tested and rejected by
evidence. Discrimination is modest overall: honest `GroupKFold(5)` CV AUC
tops out at 0.655 on English alone and 0.625 on the combined English+Hindi
model — a real ceiling with these features, not a training artifact, since
adding features past the top-10 or switching to gradient boosting both made
CV AUC worse (overfitting on ~100-200 turns). Hindi is harder than English
for this model: an English-only model dropped to 0.597 AUC on Hindi
(near-chance) before retraining on both languages combined brought it to
0.625, still well below English's 0.690. Within-turn speaker-relative
features (each pause vs that turn's own earlier pauses) were hypothesized
to cancel cross-speaker pitch/energy variance but ranked below the raw
absolute features in practice, so the shipped set is mostly absolute
features plus two positional ones. With one more day: more training turns
per language (100 turns is thin for either LogReg regularization or any
richer model), per-language calibration of the decision threshold instead
of one shared operating point, and a sequence model over the turn's pause
history (current context features are hand-built running-mean/diff
statistics, not learned) to make better use of `n_prior` structure the
positional features are only crudely capturing.
