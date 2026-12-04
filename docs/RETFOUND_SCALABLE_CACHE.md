# Task 2.6C: scalable development embedding extraction

## Full-development execution completed — 2026-12-04

After user approval, Task 2.6C was committed/pushed as
`57fc5ae7c967ebf9c4fb2b2574b2b6146f9d8173`, remotely verified, then the authorized
230-eye/115-patient CPU run completed: 225 new entries, five reused, one encoder,
113 forwards. Every entry passed an independent bounded-payload/checksum audit,
with exact fold/index/file coverage and zero forbidden/missing/duplicate/corrupt
entries. Constructor-prohibited full resume reused 230 with zero inference;
all entry files stayed unchanged. Cache operation 288.948484 s; total script
307.327838 s; peak working set 1.60 GiB; final cache/report storage 1,153,126 bytes.
Transient low system RAM was observed and is documented, not hidden.

Full commands, independent audit reproduction, resource measurements and limits:
`RETFOUND_FULL_EXTRACTION.md`; aggregate evidence:
`results/metrics/retfound_full_development.json`. Those new results remain
uncommitted for review. The bounded-verification results and earlier authorization
statements below are historical. GPU, segmentation and training remain unexecuted.
Next proposal: `TASK_2_7_PROPOSAL.md`, requiring separate approval.

## Historical bounded implementation and verification

Finalization authorization, 2026-12-04: the user accepted the bounded results and
approved milestone commit/push, followed by controlled full-development extraction
only after remote verification and resource/provenance preflight. The bounded
verification record below is preserved; subsequent extraction evidence requires
separate review before committing. No Task 2.7 implementation is authorized.

Verified on 2026-12-04; implementation awaits review and is not committed.
The full 230-eye medical-image extraction has **not** been executed and requires
separate user approval. Only five explicitly selected development eyes were used.
Task 2.6B was finalized at `81b534036270811cac734ef4b1b8f40b528655f8`, pushed to
`origin/main`, and verified against the remote with a clean tree before this task.

## Objective and unchanged scientific contract

Extend the existing cache driver to bounded batches with deterministic selection,
progress, restart and completeness checks. Use PAPILA's frozen classifier-development
partition, the unchanged approved full-frame preprocessing and frozen Nature CFP
MAE ViT-L/16 encoder. Each eye yields one finite little-endian float32[1024] vector
from pretrained token normalization followed by CLS selection. No fitting,
augmentation, split modification, classification, calibration or fusion occurs.
Successful extraction establishes neither glaucoma classification performance nor
clinical validity. This is an engineering verification, not an evaluation study.

The script remains `scripts/cache_retfound_embeddings.py`; the tests remain
`tests/test_retfound_cache.py`. The 2.6B bounded immutable NumPy loader, atomic
JSON writer, writer lock and image reader are unchanged. Its 12 allocation-safety
tests remain alongside all 31 original cache tests.

## Scope and input validation

- Default: `--selection` names an untracked, Git-ignored JSON list under
  `results/local`, containing one to three unique development image IDs.
  `--smoke` additionally requires exactly three and checks direct/resumed results.
- `--verify-five --batch-size 2` explicitly permits exactly five selected eyes
  for bounded batch verification. It cannot be combined with full-development mode.
- `--authorize-full-development` explicitly selects all eligible development eyes.
  It is mutually exclusive with `--selection`, `--smoke` and `--verify-five`.
  This option is an execution safeguard, not standing permission to run it.
- Batch size is an integer from 1 to 8, default 1. Four CPU threads are the default.
  Eight is a hard upper bound, not a guarantee that batch eight fits this computer.

Before any image is read, validate the entire frozen split SHA-256, unique dataset
and image keys, PAPILA patient/eye identity, paired laterality, patient partition
and fold consistency, and all development fold assignments. Five-eye and full
modes additionally require exactly 230 eligible binary eyes from 115 patients:

| Fold | Patients | Eyes |
|---|---:|---:|
| 0 | 24 | 48 |
| 1 | 24 | 48 |
| 2 | 23 | 46 |
| 3 | 22 | 44 |
| 4 | 22 | 44 |

These counts were recomputed from frozen local metadata in this verification.
Every selected row must be PAPILA `classifier_development`, explicitly eligible,
healthy/glaucoma, and without a known duplicate group. Calibration,
threshold-selection, final-test, segmentation-only and auxiliary images are
excluded. Reading frozen assignment metadata does not decode held-out pixels.
Sort by `image_id` before forming batches; input JSON/CSV order cannot change
progress order or nominal batch boundaries. The resolved image path must stay
under the supplied dataset root. Patient IDs and input hashes never enter public
progress messages or aggregate evidence.

Frozen split SHA-256:
`8e7e82e08975a12b5a96dc2616ba350aedac699a0626105f03fbb1dd580d53f0`.
Checkpoint SHA-256:
`e1e4f66a1b792eeb6e2efaf158f33be35c8255f36b3d17ed67cd5129da246485`.
Preprocessing version: `retfound_fullframe_pad224_imagenet_v1`.

## Cache version and compatibility decision

Use fresh schema `retfound-development-cache-v2`. Do not adopt or relabel the
three original v1 smoke entries. Although the representation code is unchanged,
automatic adoption would need additional provenance migration rules. A fresh
version is simpler and preserves the original evidence without weakening version
checks. All original three-eye cache file hashes were checked unchanged.

The fingerprint still hashes canonical computational provenance: schema,
checkpoint, split, encoder/pooling, preprocessing settings and source digests,
cache-driver source digest, dependencies, Python/platform, CPU/float32, threads,
configured batch size, seed and deterministic/matmul/autocast settings. Git commit
is recorded separately. Documentation-only commits do not invalidate a cache;
driver edits or batch-size changes conservatively do. The measured five v2 entries
can be reused by a later full run with identical provenance and input bytes.

The on-disk layout remains version/provenance, entries/key/{record.json,
embedding.npy}, index.json and unique local run reports, as documented in
`RETFOUND_CACHE.md`. V2 adds actual `inference_batch_size` to each entry record;
the index records scope, expected selection digest, completion and aggregate
patient/fold coverage. All identities, per-image fingerprints, indices and arrays
stay under ignored local storage. Public JSON excludes version keys derived from
image identities and contains computational provenance and aggregate measurements.

## Streaming, publication and resumption

Prepare at most one configured batch in scalable modes. Retain only scalar
identities, hashes and entry keys across batches, not images or embeddings.
The legacy default smoke preflight retains at most three images to preserve its
all-before-inference duplicate checks. Memory is O(batch size) for image/model
work and O(selected eyes) for small metadata. Concatenation/model temporaries
also consume memory; peak RSS, rather than input-tensor size, is the useful budget.

Hash the checkpoint once during process provenance construction. Load one encoder
lazily on the first missing batch, then reuse it. A complete resumed run constructs
no encoder, although CLI provenance still verifies the checkpoint once. Read,
hash and decode each selected source exactly once per extraction invocation from
one immutable byte snapshot. Direct verification and resume are separate passes
over the same five eyes; they deliberately revalidate current input bytes.

Validate all outputs in a batch, then flush/fsync and publish each eye by directory
rename under the existing OS writer lock. No batch-wide accumulation or delayed
end-of-run numerical save is used. A failure partway through publication retains
already published eyes. Incomplete temporary artifacts are quarantined on restart;
corrupt entries fail closed unless explicit repair is requested. No real medical
cache was deliberately corrupted during testing.

Before extraction, publish an incomplete index. Only after the exact selection's
unique identities, patient/fold metadata and every bounded embedding checksum,
shape, dtype and finite values pass does the index become complete. It describes
the current selection; extra valid historical entries remain immutable. The index
is reconstructible, and an interrupted empty/incomplete index does not invalidate
published entries. Existing entries are independently checked on each invocation.

Duplicate byte/pixel hashes are checked against earlier entries and across streamed
batches. A duplicate discovered later in a large run can leave valid earlier entries
with an incomplete index; it never produces a complete successful result. This is
necessary to avoid reading/decoding the whole dataset twice. A partial resume uses
the same nominal sorted batches but forwards only missing eyes; actual smaller
batch sizes are recorded. CPU batch equivalence is checked within the tolerance
below, not claimed to be bitwise invariant.

After each batch, stderr reports aggregate processed/total, extracted/reused,
elapsed time and an estimated remaining time. ETA includes early loading costs
and is not a resource guarantee. Exceptions stop the process; successful stdout
JSON and run reports are written only after verification succeeds.

## Actual verification

The initial cache-only run passed 57 tests in 39.804 s. Final selected-suite counts
and timings are in `results/metrics/retfound_cache_scalable_tests.json`: 57 cache
(31 original + 12 bounded-loader + 14 scalable), 93 regression and 17 encoder.
Actual final terminal summaries: `Ran 57 tests in 33.085s — OK`,
`Ran 93 tests in 4.311s — OK`, `Ran 17 tests in 0.421s — OK`; zero failures,
errors or skips across all 167 executed tests.
The 17 excluded regression IDs are listed individually in that JSON; they are the
same 13 real-data and four optimizer/checkpoint tests as Task 2.6B. Neither cache
nor encoder selection excludes tests. No excluded test is counted as passing.

New synthetic tests use temporary directories and the deterministic fake encoder
`f(x)[j] = 2*x[red,0,0] + j`, compared to independently calculated float32 values.
They cover scope/CLI gates, expected counts, folds, forbidden selection, sort order,
batch limits, `[2,2,1]` and 230-row `[7]*32+[6]` batching, incremental progress,
one model construction, interruption within/between batches, missing/wrong-fold
completeness, zero-call resume, checkpoint hashing and rejection of old schema.
The 230-row test is entirely synthetic; no 230-eye medical extraction occurred.
Existing tests retain corruption quarantine, changed inputs, NaN/Inf, invalid
dtypes/shapes, malformed NPY pre-allocation rejection and concurrent process locks.

Real CPU experiment `retfound_cache_cpu_five_20261204` used exactly five permitted
eyes from three patients, with selected fold coverage 1:2 eyes, 2:1 eye, 4:2 eyes.
The full metadata coverage above passed before pixel access. One encoder instance,
three cache forwards of sizes **[2, 2, 1]**, and five direct batch-one forwards:

- All 5 outputs were finite float32[1024]. Elementwise comparison passed
  `abs(cached-reference) <= 1e-6 + 1e-5*abs(reference)`.
- Maximum absolute difference: **0.0000057220458984375**. This is compatible with
  the combined absolute/relative tolerance; it is not a claim of error below 1e-6.
- Partial final batch maximum difference: **0.0**.
- Resume reused 5, extracted 0, invoked the encoder 0 times; a factory that raises
  on invocation enforced that condition. Resume took **2.260849 s**.
- Initial cache operation **21.874703 s**, including model load **5.799827 s**;
  direct comparisons **11.707481 s**; total script work **54.758034 s**, including
  checkpoint validation/provenance and verification.
- Peak working set **1,723,416,576 bytes (1.61 GiB)**; final RSS 1,648,869,376 bytes.
  Available RAM was 2,300,624,896 bytes before and 567,123,968 afterwards.
- Cache files before run report **26,252 bytes**; with report **30,238 bytes**;
  raw vector payload **20,480 bytes**, plus the separate **60-byte** local selection file.
  Free disk at completion was **25,161,068,544 bytes**.

Complete aggregate configuration and measurements are in
`results/metrics/retfound_cache_scalable_smoke.json`. The base Git commit identifies
Task 2.6B; source digests identify the uncommitted Task 2.6C implementation exactly.

Final review confirmed the six protected loader/publication/image-reader functions
and both original test classes (31 + 12 tests) are unchanged from Task 2.6B. No
tracked `src`, configuration or dependency file changed; the frozen split digest
is unchanged. All five new cached entries were revalidated without image access
or inference. Twenty-seven actual local cache/checkpoint/selection/split files
were confirmed ignored and untracked. Five aggregate cache JSON files were
inspected with no patient IDs, image fingerprints or absolute private paths found.
The full changed-file review found no additional material defect within the
documented local/cooperating-writer model. `git diff --check` passed. Task 2.6C
has 11 modified and three new files, with zero staged files. `origin/main` remains
the verified Task 2.6B commit. No Task 2.6C commit or push was performed.

## Reproduction and proposed full command

Use the existing environment and set `PAPILA_ROOT` only in the current process to
the existing local dataset folder containing `FundusImages`. Do not put the actual
private path or patient IDs in tracked files. The ignored five-eye selection used
here is the first five eligible IDs after deterministic sorting. Reproduce that
selection using metadata only, then run the bounded check:

```powershell
@'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path('scripts').resolve()))
import cache_retfound_embeddings as c
rows = c.validate_selection(Path('results/local/unified_splits.csv'), None,
    scope='full_development', authorize_full_development=True)  # metadata only
path = Path('results/local/retfound_cache_selection_five.json')
selected = [r['image_id'] for r in rows[:5]]
if path.exists(): assert json.loads(path.read_text()) == selected
else: path.write_text(json.dumps(selected))
'@ | .\.venv\Scripts\python.exe -B -
.\.venv\Scripts\python.exe -B scripts/cache_retfound_embeddings.py --selection results/local/retfound_cache_selection_five.json --cache-root results/local/retfound_cache/task26c_development --threads 4 --batch-size 2 --verify-five
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_retfound_cache.py -v
```

Use the unchanged regression/encoder selection command in `RETFOUND_CACHE.md`.
For the final selected-suite timing run, `torch.set_num_threads(4)` was set before
running the suites. This bounds synthetic CPU work; it does not change expected
values. Repeating the five-eye check against its existing version reuses all five
and still performs the five direct verification forwards. Use a separately named
ignored empty root only when fresh extraction itself needs to be verified again.

**Proposed command, not executed; requires explicit full-extraction approval:**

```powershell
.\.venv\Scripts\python.exe -B scripts/cache_retfound_embeddings.py --authorize-full-development --cache-root results/local/retfound_cache/task26c_development --threads 4 --batch-size 2
```

With unchanged computational provenance and inputs, this would reuse the five
v2 entries, extract the remaining 225 and validate complete 230-eye/115-patient
coverage. Do not add `--repair-corrupt` unless repair is intended. Stop/restart
with the identical command to reuse completed entries; valid versions are never
overwritten or automatically pruned.

## Resources, unexecuted checks and limitations

The complete raw payload would be `230*1024*4 = 942080` bytes (0.8984 MiB).
Reserve at least 10 MiB for a clean cache's vectors, metadata and temporary writes,
plus space for preserved versions/quarantine and the existing 3.95 GB checkpoint.
The batch-two smoke suggests roughly 10-15 minutes for 230 CPU eyes; allow 15-25
minutes including setup/verification and possible paging. This is an extrapolation
from five eyes, not an observed full-run benchmark. Peak working set was 1.61 GiB;
plan at least 2-3 GiB available for this process and system headroom. Only CPU
batch two and direct batch one have actual-checkpoint verification here. Batch
sizes 3-8 are synthetic-tested configuration paths, not measured memory guarantees.

Future GPU contract: explicitly record device identity, CUDA/cuDNN/library versions,
precision, deterministic settings, batch size and computational source; move the
unchanged float32 encoder and inputs to the same device, disable autocast, return
CPU float32 arrays, and use a separate cache fingerprint. Validate GPU memory and
batch/reference tolerances on a newly approved bounded smoke before full execution.
There is no GPU CLI support or GPU result in this CPU-only milestone; no medical
data was uploaded or dependencies installed.

Full real-development extraction/completeness, every development fold's pixels,
GPU, Linux locking and power-loss durability were not tested. Process interruption
and Windows concurrent-writer behavior were tested synthetically. Locks assume
cooperating local writers; this is not protection against malicious coordinated
filesystem modifications. Official publisher-checksum authentication and
cross-partition near-duplicate clearance remain unresolved; held-out images were
not opened to investigate them. Documentation/source versioning intentionally
favors conservative invalidation over automatic migration.

Next: review Task 2.6C implementation/evidence, explicitly authorize its commit/push
and separately authorize the proposed full-development command. Do not start
training, classification, fusion or calibration as part of that extraction.
