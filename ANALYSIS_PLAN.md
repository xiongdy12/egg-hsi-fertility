# Analysis plan for the supplementary experiments (revision 1)

Fixed on 26 December 2026, after the experiments had been started on the server and before any of their results
were seen (only the short start-up test had been read). Results are reported whatever their direction.

1. **Large permutation-invariant control (C2-L, `deepsetsR_all16`, 5.4 M parameters).** Five seeds, probabilities averaged,
   leave-one-date-out (LODO) and forward split. Reported with the same statistics as C1-C3: pooled and date-averaged
   balanced accuracy and AUC, paired differences YOLO11s - C2-L with the bootstrap over dates, and the three stricter
   analyses. The five-seed model with the default learning rate (1e-3) is the reported one. The run with 3e-4 (seed 0) only
   checks whether the control is under-tuned; it is compared with seed 0 of the reported model and given in the supplement.
   If it is clearly better, this is stated as a limitation of the control.
2. **C3 with 80 instead of 40 epochs.** Sensitivity analysis: does the permuted YOLO11s catch up when trained longer?
   C3 with the training schedule of YOLO11s stays the reported control.
3. **Holm adjustment** over all four controls (C1, C2, C2-L, C3), separately for AUC and balanced accuracy.
4. **Retrained perturbations with five seeds** (three before), with 2- and 32-pixel blocks and flattened eggs added.
   Reference: YOLO11s with the same five seeds.
5. **Scheme D, rolling retraining.** For each of the nine test dates after the gap, all models are retrained on all eggs
   collected before that date (PLS-DA with Platt scaling from inner folds, as in the forward split). Evaluated on the same
   461 eggs as scheme C. Reported: balanced accuracy and AUC, gain over the fixed model, sorting at 95 % and 99 % retention
   with thresholds from inner folds of the enlarged training set, and D followed by an offset from 16 random eggs per batch.
6. **Without the 57 flagged eggs.** Five seeds for YOLO11s, C1 and C3; paired differences with intervals.
7. **Random 70/15/15 split.** YOLO11s, C1 and their fusion with PLS-DA on the same ten repetitions as PLS-DA. Mean and SD only.
8. **Backbones, HSI networks, reduced sensors.** Five seeds instead of one; comparisons with the five-seed YOLO11s; Holm within family.
9. The primary comparison stays the AUC of YOLO11s against C1 at k = 16. No model is selected on these results.

## Addition of 27 December 2026, made after the results of part 1 had been seen

Exploratory: every image backbone, and the mean of the metrics over all six, against the permutation-invariant controls and against
PLS-DA, alone and fused with PLS-DA at w = 0.5 (`backbone_controls.py`). Reason: with five seeds two smaller backbones were better than
YOLO11s, so a statement on spatial information should not rest on YOLO11s alone.

# Part 2: architecture selected in the inner folds

Fixed on 27 December 2026, after the results of part 1 and before the experiments of this part were started.

Reason: with five seeds, two smaller backbones (MobileNetV3-small, EfficientNet-B0) had a higher AUC than YOLO11s, and C2-L with
a learning rate of 3e-4 was slightly better than with 1e-3 (seed 0). Reporting the best network of either kind on the outer folds
would be a selection on the evaluation data, so the selection is moved to the inner folds.

1. **Candidates, all with k = 16 and the settings used so far.** Image networks: YOLO11n, YOLO11s, YOLO11m, ResNet-18,
   MobileNetV3-small, EfficientNet-B0. Permutation-invariant networks: C1, C2, C2-L (1e-3 and 3e-4), and YOLO11s,
   MobileNetV3-small and EfficientNet-B0 trained on permuted pixels.
2. **Selection.** In every outer fold, separately for the two groups, the candidate with the highest pooled AUC in five-fold
   date-grouped validation within the training dates (seed 0, as for the projection width). Its five-seed mean gives the outer scores.
3. **Comparison.** Selected image network against selected permutation-invariant network: AUC (main measure) and balanced accuracy,
   bootstrap over dates and the three stricter analyses. Both also fused with PLS-DA (w = 0.5) and compared with PLS-DA.
4. **Permuted pixels in other backbones.** Intact against permuted for MobileNetV3-small and EfficientNet-B0 (five seeds).
5. **Forward split.** All backbones and C2-L (3e-4), five seeds, without recalibration; the same selection within the training dates.
6. YOLO11s, chosen before the first evaluation, stays the main model of the article. Part 2 is reported whatever its direction.

## Addition of 28 December 2026, made after the results of part 2 had been seen

Exploratory: the mean over the six backbones also against C2-L with a learning rate of 3e-4 (which the inner folds preferred to 1e-3 in
23 of 25 outer folds), the selected image network against YOLO11s, and the two fusions with YOLO11s and with C2-L (3e-4).
