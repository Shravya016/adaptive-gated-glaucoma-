# Task 2.6B — Versioned development-only RETFound embedding cache

Current scalable interface and verification: `RETFOUND_SCALABLE_CACHE.md`.
Task 2.6B was finalized at `81b534036270811cac734ef4b1b8f40b528655f8`.
The Task 2.6B descriptions/commands below are historical. The current driver uses
fresh schema v2, keeps the three-eye default, and adds explicit five-eye verification
and full-development authorization. Its loader correction is preserved. Repeating
an old command with current source creates a new version rather than adopting v1.
To reproduce the historical compatibility-only script, use the Task 2.6B revision
in a separate checkout; do not bypass current schema checks.

Loader correction and final review evidence are in
`RETFOUND_CACHE_CORRECTION.md`: 43 cache tests now pass, and existing entries
were checked without encoder inference. The original 31-test smoke record below
is preserved as historical evidence. The loader now validates bounded immutable
NPY bytes, including the header and exact payload, before numerical allocation.

Implemented and verified on 2026-12-04 following explicit task approval.
Review state: uncommitted; commit/push require new user approval. No full
development extraction, training, fine-tuning, fusion or calibration was performed.
Successful extraction is an implementation check, not evidence of glaucoma
classification performance or clinical validity.

## Scope and contracts

`scripts/cache_retfound_embeddings.py` reuses the unchanged approved
`preprocess_retfound` and `FrozenRETFoundEncoder`. The CLI accepts a local JSON
list of one to three explicitly selected PAPILA image IDs. It has no bulk/all
option. `--smoke` requires exactly three. The selection must be untracked and
Git-ignored under `results/local/`. Dataset paths are supplied at runtime through
`PAPILA_ROOT` or `--dataset-root`; no private absolute path is saved in source,
public evidence or cache provenance. There are no additional dependencies.

Inputs: frozen `results/local/unified_splits.csv`, explicit selection, existing
PAPILA root, existing approved checkpoint, cache root and CPU thread count.
Output: one NumPy `.npy` float32 vector `[1024]` per selected eye, local JSON
entry records, provenance, a selection index and a unique local run report.
Arrays use `np.save(..., allow_pickle=False)` and `np.load(..., allow_pickle=False)`.
All generated vectors, patient identities, image/content fingerprints and selection
indices remain under Git-ignored `results/local/retfound_cache/`.

The low-level `run_cache` function exposes a factory, expected split digest and
fault callback for synthetic tests. These are trusted Python test seams, not
CLI bypass flags. Production runs should use the CLI, which pins the real split,
checkpoint, output policy and computation settings.

## Partition and input validation

Before any image access or encoder construction:

1. Require one to three unique explicit IDs and verify the exact frozen split
   SHA-256. Never regenerate or modify the split file.
2. Validate schema and unique `(dataset, image_id)` keys. Check all PAPILA patient
   metadata: exactly OD and OS, consistent patient number and laterality, both
   eyes in the same partition/fold, and development folds restricted to 0–4.
3. Allow only selected PAPILA `classifier_development` rows with binary clinical
   eligibility and no known duplicate-group flag. Reject unknown IDs, auxiliary
   sources, calibration, threshold-selection, final-test and segmentation-only rows.
4. Verify the approved checkpoint digest and construct computational provenance.
   The encoder is loaded lazily only if a validated selected entry needs extraction.

Reading the unified frozen assignment metadata is necessary to validate patient
separation; it does not open held-out images, clinical workbooks, masks or any
auxiliary dataset. Only selected `FundusImages/<image_id>.jpg` files are opened.
Path resolution must remain within the supplied dataset root. The bytes read are
both hashed and decoded, avoiding a separate hash-versus-decode file read.

Within each selection, and against existing valid entries of the same computational
version, reject identical source bytes or decoded RGB pixels under different image
IDs. RGB digests include image dimensions. Existing duplicate-group metadata is
honored. Comprehensive near-duplicate/cross-partition screening remains unresolved:
no new held-out image fingerprints are generated, and this cache does not claim
complete overlap clearance or authorize later training. Future segmentation
features must still satisfy the independent out-of-fold requirement.

## Version identity and cache schema

Let `J` be UTF-8 JSON with sorted keys, compact separators and no NaN/Infinity.
The computational version is `SHA256(J(provenance))`. Each entry key is
`SHA256(J(identity))`. This is deterministic content addressing, not a learned
algorithm or a claim of cryptographic publisher authentication.

Computational provenance includes:

- Schema `retfound-development-cache-v1`.
- Checkpoint SHA-256
  `e1e4f66a1b792eeb6e2efaf158f33be35c8255f36b3d17ed67cd5129da246485`.
- Split SHA-256
  `8e7e82e08975a12b5a96dc2616ba350aedac699a0626105f03fbb1dd580d53f0`, seed 20261129.
- Nature CFP MAE ViT-L/16, input 224, embedding width 1024, pretrained token
  LayerNorm followed by CLS selection.
- Preprocessing `retfound_fullframe_pad224_imagenet_v1`: full-frame black square
  padding, odd extra right/bottom, Pillow bicubic 224, /255, ImageNet mean/std,
  no EXIF rotation. Exact constants are serialized.
- LF-normalized SHA-256 of preprocessing, encoder and this cache script.
- Python, NumPy, Pillow, torch, torchvision and timm versions; OS, architecture
  and processor identity; CPU device; float32 computation and embedding dtype;
  batch one, CPU threads, deterministic algorithms, highest matmul precision,
  disabled autocast, seed 20261204 and `degradation=none`.

The full Git commit is stored separately in run metadata. A documentation-only
commit changes that metadata but not the computational fingerprint. Source digests
identify uncommitted code exactly; they normalize CRLF/LF to avoid platform-only
invalidation. Other edits to the three computational source files conservatively
invalidate the version, including comments in those source files.

```text
results/local/retfound_cache/<run-root>/
  .writer.lock
  <computational-version>/
    provenance.json
    index.json
    entries/<entry-key>/
      embedding.npy
      record.json
    quarantine/<unique-preserved-artifact>
  run-<unique-id>.json
```

`record.json` stores version, identity, output checksum, shape and dtype. Identity
contains dataset, image ID, patient group, partition, fold, laterality, original
byte SHA-256 and decoded RGB SHA-256. It contains no diagnosis or absolute path.
`index.json` is a reconstructible view of the latest explicit selection, containing
entry keys, completion flag and run metadata. It is not the integrity authority;
each referenced entry is validated independently. Unique run reports preserve
earlier selection/run records even when the latest index view changes.

Changed computation creates another version directory. Changed input bytes create
another immutable entry key in the same version. Original valid embeddings are
never overwritten. No cache deletion or automatic pruning is implemented.

## Atomic publication, resumption and recovery

A nonblocking OS lock covers preparation, duplicate checks, validation and writes:
`msvcrt.locking` on Windows; `fcntl.flock` on Linux. The persistent lock file is
never deleted to guess whether another process is alive. The OS releases the lock
on normal exit, exceptions and process termination. Windows behavior was tested;
Linux is implemented but not executed in this session.

Write each vector and its record into a unique `.pending-*` directory, flush and
fsync the files, validate the pending entry, then rename the directory into place.
Publish the index through a temporary file and atomic replacement after entries
complete. File contents are bounded on load; validate exact shape, float32 dtype,
finiteness, checksum, identity, version and declared metadata, and reject trailing
array bytes. Never enable pickle or substitute a failed embedding with zeros.

On resume, validate current selected input fingerprints and every existing entry
in that computational version. Reuse only matching complete entries. A completed
directory published before an interrupted index update is reusable. Pending files
and directories are moved into quarantine. A corrupt index is preserved in
quarantine and reconstructed from validated entries. Corrupt entry data fail
closed by default; `--repair-corrupt` explicitly quarantines the damaged entry
and recomputes it only if it belongs to the current permitted selection. It never
opens additional images. The `repaired` counter counts quarantined corrupt entries;
`extracted` separately records selected entries actually recomputed.

Missing/stale/corrupt provenance with existing entries fails closed. Recovery
never invents provenance. An interrupted initial provenance write without entries
can be quarantined and retried. The design handles process interruptions; it does
not claim proven durability through hardware/power failure on every filesystem.
Checksums detect accidental corruption, not adversarial edits to data and metadata.

## Reproduction

From the repository root, use the existing environment. Supply the existing PAPILA
root through a process-local environment variable; do not download it again.
`results/local/retfound_cache_selection.json` is the ignored explicit three-eye
list created for this run. Its IDs are intentionally absent from public docs.

```powershell
$env:PAPILA_ROOT = '<existing PAPILA folder containing FundusImages>'
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_retfound_cache.py -v
.\.venv\Scripts\python.exe -B scripts/cache_retfound_embeddings.py --selection results/local/retfound_cache_selection.json --cache-root results/local/retfound_cache/task26b_smoke --threads 4 --smoke
# Resume without direct-comparison forwards:
.\.venv\Scripts\python.exe -B scripts/cache_retfound_embeddings.py --selection results/local/retfound_cache_selection.json --cache-root results/local/retfound_cache/task26b_smoke --threads 4
```

The smoke command compares three direct forwards against cached outputs at
`rtol=1e-5, atol=1e-6`, then resumes with a factory that raises if any encoder is
requested. It uses exactly one real encoder instance even when direct checks are
requested. Repeating against an existing complete cache reuses it; use a fresh
ignored run root only when intentionally verifying fresh extraction. No force or
overwrite option exists. Dataset-root configuration was scoped to the smoke child
process in the executed run, not changed in user/system environment settings.

For the existing 93-test regression and 17-test encoder selections, use the command
below. The 31 cache tests are counted separately. The exact 17
excluded IDs are also saved in `results/metrics/retfound_cache_tests.json`: 13
real-data tests and four optimizer/checkpoint tests. No excluded test is counted
as passed or skipped.

```powershell
@'
import unittest
def flatten(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite): yield from flatten(test)
        else: yield test
tests = [t for t in flatten(unittest.defaultTestLoader.discover('tests'))
         if type(t).__module__ != 'test_retfound_cache']
methods = {'test_one_backward_step_changes_a_parameter',
           'test_checkpoint_restores_rng_history_and_early_stopping',
           'test_resume_payload_keeps_the_best_weights',
           'test_backward_updates_parameters_and_checkpoint_reloads'}
encoder = [t for t in tests if type(t).__module__ == 'test_retfound']
rest = [t for t in tests if type(t).__module__ != 'test_retfound']
excluded = [t for t in rest if 'Real' in type(t).__name__ or t._testMethodName in methods]
regression = [t for t in rest if t not in excluded]
assert (len(regression), len(excluded), len(encoder)) == (93, 17, 17)
for t in excluded: print('EXCLUDED:', t.id())
for selection in (regression, encoder):
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(selection))
    if not result.wasSuccessful() or result.skipped: raise SystemExit(1)
'@ | .\.venv\Scripts\python.exe -B -
```

## Actual verification results

```text
Cache:      Ran 31 tests in 14.898s — OK
Regression: Ran 93 tests in 3.797s — OK
Encoder:    Ran 17 tests in 0.443s — OK
```

141 passed in total; zero failures, errors and skips. Cache and dedicated encoder
exclude none. Regression excludes the 17 named historical tests. The initial
27-test cache suite passed before four further cases were added; no failed test
result was suppressed. Existing preprocessing, encoder, split implementation and
dependency files remain unchanged. The frozen CSV digest also still matches.

Independent fake-encoder formula: `f(x)[j] = 2*x[red,0,0] + j`. A constant red
255 square has expected `2*(1-.485)/.229 + j`, checked at absolute tolerance
2e-6. For three vectors, expected raw payload `3*1024*4 = 12288` bytes matches
the recorded payload. Tests cover invalid shape/dtype/NaN/Inf, forbidden access,
patient/fold errors, duplicates, changed inputs, versioning, pickle rejection,
corruption, interrupted initialization/data/publication, index rebuilding and
separate-process concurrent locks/abrupt-exit lock release.

Synthetic recovery observations: corruption fails without repair; explicit repair
quarantines one corrupt entry, recomputes one and reuses two. Interruption after
array writing quarantines one incomplete entry and extracts three. Interruption
after publication reuses one and extracts two. Corrupt-index recovery reuses all
three with zero inference calls. Real medical cache entries were not deliberately
corrupted; these destructive fault injections use temporary synthetic fixtures.

Actual real-checkpoint experiment: `retfound_cache_cpu_smoke_20261204`, based on
Git commit `b408f4b015b819af6c79bc0be22ac0ec99ff5c91` plus the uncommitted source
digests recorded in `results/metrics/retfound_cache_smoke.json`.

| Measurement | Observed result |
|---|---|
| Unique permitted development eyes | 3 |
| Real encoder instances / extraction forwards | 1 / 3 |
| Cached outputs | `[3,1024]`, float32, all finite |
| Direct comparison forwards / maximum absolute difference | 3 / 0.0 |
| Resume: extracted / reused / encoder calls | 0 / 3 / 0 |
| Identical embedding pairs / zero vectors | 0 / 0 |
| Aggregate L2 norm range | 32.251541–34.874168 |
| Model load | 6.200377 s |
| Initial cache operation, including model load | 16.264963 s |
| Three direct comparisons | 5.667616 s |
| Resume including image revalidation | 0.826520 s |
| Total measured script work | 31.558774 s |
| Peak process working set | 1,548,259,328 bytes, about 1.44 GiB |
| RSS after smoke | 1,479,311,360 bytes |
| Available system RAM before / after | 1,247,670,272 / 653,672,448 bytes |
| Embedding payload / cache before run report | 12,288 / 16,295 bytes |
| Cache including run report / selection file | 19,604 / 38 bytes |
| Free disk reported after smoke | 29,111,361,536 bytes |

L2 and pair diagnostics were computed from the three safe-loaded cached arrays
after the smoke, without another encoder or image access. They are aggregate
integrity observations, not clinical measurements. Logical storage counts sum
file lengths, not filesystem allocation units. Total script time excludes Python
startup/imports and final report serialization. This was one memory-constrained
CPU run; regression checks overlapped part of its invocation. It is not a stable
throughput benchmark. GPU execution is not offered by this bounded cache CLI.

## Limits and next boundary

Only three of the 230 development eyes were extracted. Raw float32 payload for
230 would be 942,080 bytes (about 0.90 MiB), before headers/metadata; reserving
10 MiB for a clean cache remains reasonable. This is storage arithmetic, not
permission for full extraction. The checkpoint already occupies about 3.68 GiB.
Earlier 1.25–2.44 s/eye timings imply roughly 5–10 minutes of forward compute for
230 eyes, excluding loading, hashing, decoding and paging; that extrapolation is
unmeasured. The actual three-eye timing above is the evidence for this task.

Official checksum authentication, immutable upstream-source pinning, comprehensive
near-duplicate overlap clearance, GPU verification, preprocessing/pooling sensitivity
and clinical performance remain unresolved. Whole-version entry verification favors
correctness over scaling efficiency. Current-version duplicate detection does not
compare all historical versions. Exact duplicate embeddings can arise from distinct
images becoming identical after lossy preprocessing; the observed zero identical
pairs is a diagnostic only, not a general validity criterion.

The next action is user review of Task 2.6B and its uncommitted changes. Only after
review should a separately authorized finalization/commit milestone occur. Any
larger extraction or downstream modeling needs its own explicit task approval.
