# Task 2.6A finalization — 2026-12-04

The user approved review, final verification, documentation reconciliation,
commit and push of the completed Task 2.6A milestone. The authoritative
2026-12-02 completion evidence remains in `RETFOUND_ENCODER.md` and
`RETFOUND_PREPROCESSING.md`; earlier blockers are historical. No implementation,
architecture, preprocessing, dependency or split changed during finalization.
Task 2.6B is not implemented and requires separate approval.

## Executed verification

The existing Python 3.11.5 virtual environment could not launch within the
restricted sandbox. The same executable worked outside the sandbox; no repair,
installation or interpreter substitution was performed. `pip check` returned
`No broken requirements found.` The two requested selections then returned:

```text
Original tracked source/test files: 32 changed: []
All four smoke-record source hashes match
Ran 93 tests in 5.014s
OK
Ran 17 tests in 0.651s
OK
```

Regression: 93 passed, including all 16 approved preprocessing tests; 17
deliberately excluded. Dedicated encoder: 17 passed, none excluded. Both had
zero failures, errors and skips. No excluded test is counted as passing.
The original 32 source/test files match HEAD after Git line-ending normalization;
all four byte-level SHA-256 values in the original smoke report match exactly.
Those four hashes describe the tested working-tree bytes. Git normalizes CRLF
to LF when staging the preprocessing module, so its Git-blob digest differs
without a code change. The staged audit verifies equality after only that
normalization; `results/metrics/retfound_finalization.json` records both digest
sets. The first strict byte-digest audit flagged this difference and it was
resolved by inspecting the bytes, without editing implementation or tests.

Independent checks include channel arithmetic `(pixel/255 - mean)/std`, the
8-by-4 pixel-center mapping `(0,0) -> (13.5,69.5)`, and synthetic CLS outputs
2 and 6 from input means 1 and 3 with a weight of 2. These passed alongside
normal, boundary and invalid-input tests. The meta-device architecture count
matches `990208 + 24 * 12596224 + 2048 = 303301632` parameters. Test locations:
`tests/test_retfound_preprocess.py` and `tests/test_retfound.py`.

The 13 real-data exclusions are:

```text
test_chaksu.RealChaksuSampleTests.test_index_matches_the_published_counts
test_chaksu.RealChaksuSampleTests.test_sample_images_and_masks_decode
test_chaksu.RealChaksuSampleTests.test_saved_full_validation_matches_the_index
test_manifest.RealManifestTests.test_no_records_are_dropped_and_labels_stay_separate
test_mask_utils.RealPapilaMaskTests.test_all_eyes_produce_four_full_resolution_masks
test_mask_utils.RealPapilaMaskTests.test_wrapper_matches_a_direct_polygon_call_for_one_contour
test_papila.RealPapilaTests.test_experts_are_not_the_same_array
test_papila.RealPapilaTests.test_fundus_file_count_matches_without_using_the_loader_index
test_papila.RealPapilaTests.test_labels_match_an_independent_read_of_both_workbooks
test_papila.RealPapilaTests.test_one_contour_matches_a_direct_loadtxt
test_papila.RealPapilaTests.test_published_counts
test_preprocess.RealDevelopmentImageTests.test_one_papila_and_one_chaksu_development_image
test_segmentation_dataset.RealSmokeShapeTests.test_two_development_images_keep_separate_targets
```

The four optimizer/checkpoint exclusions are:

```text
test_gating.GateTests.test_backward_updates_parameters_and_checkpoint_reloads
test_unet.UNetTests.test_checkpoint_restores_rng_history_and_early_stopping
test_unet.UNetTests.test_one_backward_step_changes_a_parameter
test_unet.UNetTests.test_resume_payload_keeps_the_best_weights
```

The encoder suite does create tiny synthetic checkpoint fixtures in temporary
directories to exercise safe loading. It performs no optimizer steps and never
loads or overwrites the existing research checkpoints. The regression retains
local-manifest partition tests, which read metadata without decoding images.

Reproduce both exact selections in one PowerShell invocation from the repo root:

```powershell
@'
import unittest
def flatten(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from flatten(test)
        else:
            yield test
tests = list(flatten(unittest.defaultTestLoader.discover('tests')))
methods = {
    'test_one_backward_step_changes_a_parameter',
    'test_checkpoint_restores_rng_history_and_early_stopping',
    'test_resume_payload_keeps_the_best_weights',
    'test_backward_updates_parameters_and_checkpoint_reloads',
}
dedicated = [t for t in tests if type(t).__module__ == 'test_retfound']
rest = [t for t in tests if type(t).__module__ != 'test_retfound']
excluded = [t for t in rest if 'Real' in type(t).__name__
            or t._testMethodName in methods]
regression = [t for t in rest if t not in excluded]
assert (len(regression), len(excluded), len(dedicated)) == (93, 17, 17)
for t in excluded:
    print('EXCLUDED:', t.id())
for selection in (regression, dedicated):
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(selection))
    if not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
'@ | .\.venv\Scripts\python.exe -B -
```

## Checkpoint and artifact evidence

Rechecked on 2026-12-04, without loading a model or reading medical images:

```text
Checkpoint bytes: 3952489221
SHA-256: e1e4f66a1b792eeb6e2efaf158f33be35c8255f36b3d17ed67cd5129da246485
Checkpoint archive CRC: PASS; 1192 entries
git check-ignore: checkpoints/ rule matches the actual checkpoint
git ls-files checkpoints pretrained_weights outputs results/local cache embeddings features: empty
```

The digest equals the 2026-12-02 local digest. The recorded official size match,
safe loading, 294/294 required tensors, 303301632/303301632 parameters,
104 allowed unused decoder tensors, zero missing/unexpected keys, zero trainable
parameters and three-eye inference remain the actual 2026-12-02 results. Full
checkpoint inference and medical-image previews were not repeated during this
finalization. Six preprocessing previews were accepted by the user on 2026-12-02.
No new claim of visual acceptance or clinical performance is made.

The complete original smoke report and original encoder documentation are
preserved under ignored `outputs/task26a_finalization/`. The public JSON retains
aggregate statistics, provenance, digests and loading evidence; ordered per-eye
norms, pairwise records and per-eye timings remain local. No raw embedding array,
medical image, patient-level table, private absolute path, credential or checkpoint
belongs in this commit. Historical experiments and measurements remain preserved.
The Git review uses an explicit file list, staged-content inspection and
`git diff --cached --check` before committing.

## Limits and stopping point

Official checksum comparison remains unavailable (masked upstream metadata);
local digest and CRC do not independently authenticate the publisher's bytes.
The recorded official source reference is a mutable branch. CPU smoke results
do not establish GPU compatibility, cross-version determinism, clinical
performance or full-dataset throughput. Full-frame padding is the approved
deviation from the upstream crop transform; its effect is unmeasured.

Existing standalone-gate validation and projection-before-gating discrepancies
remain unresolved and are outside this milestone. Cross-source near-duplicate
screening and permission for private Kaggle medical-data processing are also
unresolved. No training, fine-tuning, full extraction, fusion or new dataset work
is authorized by this finalization.

Commit and push are explicitly authorized for this milestone. The resulting
commit is identified by `git log -1 --format=%H -- docs/RETFOUND_FINALIZATION.md`;
the session handoff reports the actual push and `origin/main` verification.
