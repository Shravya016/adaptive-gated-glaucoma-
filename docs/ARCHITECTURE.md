# Approved Architecture (summary)

Project: Adaptive Gated Fusion of Hybrid Features for Calibrated Glaucoma Screening
(M.Tech dissertation, Phase-II implementation of the Phase-I design).
All performance claims are hypotheses until tested; this file describes the design only.

## Pipeline
1. **Preprocessing**: keep the original image; resize and normalise for the models; store
   the exact inverse mapping so contours can be drawn on the original photo.
2. **Branch 1 - frozen RETFound encoder**: deep image embedding. Task 2.6A Part 2
   implements the official Nature CFP MAE ViT-L/16 backbone with its pretrained
   token normalization followed by CLS selection, yielding 1024 features. All
   backbone parameters are loaded and frozen; see `RETFOUND_ENCODER.md` for
   actual verification and the development-only pooling ablation plan.
3. **Branch 2 - segmentation**: RETFound-based optic disc and cup segmenter (primary);
   lightweight U-Net (comparative baseline only). Output: disc and cup probability maps.
   Task 2.7A adds only a frozen native-224 spatial adapter: final pretrained token
   LayerNorm output, CLS excluded, 196 raster patches mapped to [B,1024,14,14].
   It shares the existing backbone without extra weights. Task 2.7B verifies
   actual-checkpoint spatial equivalence on synthetic RGB and adds a trainable
   126,978-parameter projection/progressive-upsampling decoder, disc then cup
   logits. Encoder input stays 224; output is 224 or a 512 logit-only resize.
   No positional interpolation, higher-resolution encoder or training. Task 2.7C
   registers separate expert masks through the exact approved full-frame padding
   and nearest-neighbor resize, preserving original flags and inverse coordinates.
   Its six-eye visual check is complete. A training loader/run remains pending;
   the original U-Net retinal-field-crop pipeline is unchanged. See
   `RETFOUND_SPATIAL.md`, `RETFOUND_SEGMENTATION.md` and `RETFOUND_GEOMETRY.md`.
4. **Biomarkers** from the masks: vertical cup-to-disc ratio, rim thickness in the inferior,
   superior, nasal, temporal quadrants, ISNT-rule features (eye laterality required).
5. **Segmentation uncertainty**: one score per image from the probability maps.
6. **Adaptive gate**: uncertainty -> biomarker weight in [0, 1]; low weight when
   segmentation is unreliable.
7. **Fusion**: RETFound embedding + gate-weighted biomarker vector -> classifier -> raw logit.
8. **Temperature scaling**: calibrated glaucoma probability.
9. **Screening policy** (dual threshold): requires prediction confidence >= minimum AND
   segmentation uncertainty <= maximum.
   - Both pass -> definitive Screen Positive / Screen Negative with overlays and biomarkers.
   - Attempt 1 fails the uncertainty check -> ask for ONE replacement photo of the same eye.
   - Attempt 2 fails, confidence too low, or no replacement -> INCONCLUSIVE, recommend a
     full eye examination.
   - Maximum 2 attempts.

## Classes in the Phase-I design
ScreeningInterface, ScreeningSession, ScreeningPolicy, ImagePreprocessor,
GatedFusionClassifier, TemperatureCalibrator, RETFoundEncoder, DiscCupSegmenter,
BiomarkerAnalyzer, ScreeningReport.

## Open design decisions (to be settled with evidence, then logged in DESIGN_DECISIONS.md)
- Exact uncertainty formula and its validation against real segmentation errors.
- Gate form (compare deterministic, MLP, monotonic) and feature projection sizes.
- Segmentation input resolution / optic-disc ROI cropping.
- Final dataset combination and split design (see the data rule).
- How to handle invalid segmentations (validity flags, forced referral).

## Scope notes
- Research screening-support prototype; not a clinically validated diagnostic tool.
- Deliverable interface: command-line screening script producing overlay, biomarkers,
  calibrated probability, and decision (web frontend not planned; confirm with supervisors).
