# Task 2.6B bounded-loader correction — 2026-12-04

Historical verification record: the user subsequently accepted this correction;
Task 2.6B was committed and remotely verified at
`81b534036270811cac734ef4b1b8f40b528655f8`. Later bounded Task 2.6C work is recorded
in `RETFOUND_SCALABLE_CACHE.md`. The approval/status statements and proposal below
describe the earlier correction stage. Reproduce the v1 compatibility script at
that historical revision; current v2 deliberately rejects implicit v1 adoption.

Status at correction verification: implemented and verified, awaiting user review. Nothing had been staged,
committed or pushed. This correction was explicitly approved after focused review
found a material pre-allocation validation defect. It does not change embeddings,
preprocessing, encoder architecture, split assignments or inference mathematics.

## Root cause and corrected contract

The original loader capped the on-disk file size, checked the recorded checksum,
then called `np.load` before checking the decoded array shape. A 128-byte synthetic
NPY header declaring one billion float32 elements reached a request for
4,000,000,000 payload bytes. The review intercepted that request before allocation.
Its synthetic checksum matched; ordinary modified bytes with a stale checksum were
already rejected. No medical cache was corrupted and no large allocation occurred.

The corrected `load_entry` reads a single immutable byte snapshot. It requests at
most 5,133 bytes and rejects anything above the supported 5,132-byte file ceiling.
The limit follows `12-byte maximum prefix + 1024-byte header + 4096-byte payload`.
Entry JSON records are also read through a capped 65,537-byte read and rejected
above 65,536 bytes, including the existing-entry scan.

Before numerical loading it verifies, in order:

1. SHA-256 of those exact bytes against the recorded embedding checksum.
2. NPY magic and a complete version prefix; supported versions are 1.0 and 2.0.
3. A complete little-endian header-length field (2 or 4 bytes), with header length
   between 1 and 1,024 bytes, before invoking any header parser.
4. Total length equals prefix + declared header + exactly 4,096 payload bytes.
5. NumPy's public `read_array_header_1_0` or `read_array_header_2_0`, with the same
   header ceiling, returns exact shape `(1024,)` and simple little-endian float32
   (`dtype.str == '<f4'`). Object, structured, subarray, big-endian and other
   numerical dtypes are rejected. C/Fortran order flags have identical layout
   for this one-dimensional vector and either valid boolean is accepted.

Only then does `np.load(BytesIO(snapshot), allow_pickle=False)` decode the already
validated 4,096 bytes. Finiteness and the existing output contract are checked
afterwards. The checksum, structural checks and numerical decode use identical
bytes even if the filesystem path changes. There is no reopen between those steps.
NumPy parser failures, including malformed-token errors, become `CacheError`.
Existing quarantine and explicit-repair behavior is unchanged.

The existing Windows/CPU artifacts use the approved little-endian float32 format.
No custom literal/header parser was introduced: only the small fixed binary prefix
is inspected before using the installed NumPy header readers. Pickle stays disabled.

## Verification and historical evidence

```text
Cache:      Ran 43 tests in 12.481s — OK
Regression: Ran 93 tests in 3.307s — OK
Encoder:    Ran 17 tests in 0.283s — OK
```

153 passed; zero failures/errors/skips. The cache suite contains the original 31
tests plus 12 targeted tests. Cache and encoder suites exclude none. Regression
excludes the same 13 real-data and four optimizer/checkpoint tests, individually
listed in `results/metrics/retfound_cache_correction.json`. No excluded test is
counted as passing. The previous 31-test result and original three-eye inference
evidence remain unchanged in their original JSON files.

New tests cover the billion-element shape both with and without a 4,096-byte
payload, oversized length fields, malformed headers and unmatched tokens, magic,
versions, dimensions, dtype and byte order, object/structured formats, truncated
payloads, trailing bytes, a strict read ceiling, wrong checksums, valid v1/v2
entries and replacement of the source path after validation. Malformed fixtures
have matching checksums. Tests patch `np.load` to fail if numerical loading is
reached, proving rejection before numerical allocation. Oversized-header tests
also prohibit entry into the NumPy header parser. Valid outputs match the
independent expected vector `arange(1024, dtype='<f4')` exactly.

All malformed-file and deliberate-corruption tests use synthetic temporary files.
The original cache source was reconstructed from the bounded edit and verified
against its original smoke SHA-256, then preserved locally as
`outputs/retfound_cache_review/pre_correction_cache_source.py.txt`.
The original review reproduction and test timings remain historical evidence;
they were not replaced with the corrected result.

## Existing medical-cache compatibility, without encoder inference

The corrected loader validated all three original smoke entries. Their recorded
checksums matched and their values matched an independent little-endian payload
decode exactly. All original cache file hashes were identical before and after.

An isolated ignored copy of the original version was resumed using its unchanged
historical provenance and the same three permitted development eyes. It reused
three entries, extracted zero, constructed zero encoders and invoked zero encoder
forwards. Resume took 1.003118 s. The three selected images were revalidated;
no held-out image or auxiliary dataset was accessed. No checkpoint inference was
repeated. This verification establishes storage compatibility, not model accuracy.

Important provenance distinction: the cache script itself is part of the version
fingerprint. Its loader-only correction changes the default CLI version ID even
though the embedding calculation is unchanged. The compatibility check deliberately
used the preserved historical version; it did not silently relabel old embeddings
as outputs of new code or enable automatic cross-version reuse. A future scalable
task must explicitly verify and record compatible adoption if reuse is approved.

## Reproduce

Run the full cache tests from the repository root:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_retfound_cache.py -v
```

The exact 93-regression/17-encoder command in `RETFOUND_CACHE.md` is unchanged.
It excludes the separately executed cache module before selecting those suites.
The following compatibility-only check uses an existing process-local PAPILA_ROOT,
copies the old version to a new ignored directory and fails if any encoder is
requested. It never modifies or damages the original entries:

```powershell
@'
import json, os, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path('scripts').resolve()))
import cache_retfound_embeddings as c
original = Path('results/local/retfound_cache/task26b_smoke')
reports = list(original.glob('run-*.json'))
assert len(reports) == 1
report = json.loads(reports[0].read_text())
version = report['first']['version']
before = {str(p.relative_to(original)): c.file_sha(p)
          for p in original.rglob('*') if p.is_file()}
copy_root = Path('results/local/retfound_cache/correction_recheck')
assert not copy_root.exists(), 'Use a fresh ignored verification directory'
shutil.copytree(original/version, copy_root/version)
index = json.loads((original/version/'index.json').read_text())
for key in index['entries']:
    entry = original/version/'entries'/key
    record = json.loads((entry/'record.json').read_text())
    c.load_entry(entry, record['identity'], version)
def forbidden_factory():
    raise AssertionError('No encoder construction or inference is allowed')
result = c.run_cache(
    split_path=Path('results/local/unified_splits.csv'),
    selected=json.loads(Path('results/local/retfound_cache_selection.json').read_text()),
    dataset_root=Path(os.environ['PAPILA_ROOT']), cache_root=copy_root,
    provenance=report['provenance'], encoder_factory=forbidden_factory,
    run_metadata=index['run_metadata'])
assert (result['reused'], result['extracted'], result['encoder_calls']) == (3, 0, 0)
assert before == {str(p.relative_to(original)): c.file_sha(p)
                  for p in original.rglob('*') if p.is_file()}
print('Three entries validated; resume reused 3; encoder calls 0; originals unchanged')
'@ | .\.venv\Scripts\python.exe -B -
```

## Focused review and limits

- Leakage: frozen split digest, patient grouping and folds precede image access;
  forbidden partitions and known duplicate groups fail closed. Only the same
  three explicit permitted images were revalidated. The bound is per invocation;
  it is not a cumulative authorization mechanism across deliberately different runs.
- Identity: unrelated documentation commits affect separate Git metadata only.
  Computational source changes conservatively invalidate the version, as above.
- Publication/recovery: vectors and records are flushed and published by directory
  rename under a writer lock; index publication is atomic replacement. Interrupted
  temporary files and corrupt entries are preserved in quarantine. Corrupt index
  recovery and explicit entry repair remain covered by the original tests.
- Locks: OS locks prevent overlapping cooperating writers and are released after
  process exit. Persistent lock files are not treated as stale ownership tokens.
- Safe loading: bounded immutable numerical bytes, NumPy header parsing, exact
  payload validation and pickle-disabled loading address the material defect.
- Paths/privacy: input IDs come from the verified manifest and strict PAPILA naming;
  resolved image paths remain under the supplied root. CLI selection/output paths
  require ignored local storage. Generated identities and image fingerprints stay
  local; public evidence contains aggregate results and computational provenance.
- Memory/runtime: current input preparation is bounded by three eyes. A checkpoint
  is hashed once per process and the encoder is loaded at most once, lazily. Resume
  revalidates images; it does not silently trust mutable input files. Streaming,
  batching and more efficient whole-version auditing belong to Task 2.6C.

No additional material defect was identified within the documented local-workspace
and cooperating-writer model. This is not an adversarial-filesystem security audit.
Linux locking, GPU execution and filesystem power-loss durability remain unverified.
Checksums detect corruption, not malicious coordinated edits to records and data.
Near-duplicate/cross-partition overlap clearance and official publisher-checksum
authentication remain unresolved. Clinical classification performance and validity
are not established by extraction or loader verification.

Next: user review and explicit Task 2.6B finalization approval. Task 2.6C remains
unimplemented; no full extraction, training, split change, staging, commit or push.

## Proposed next tasks — not implementation approval

First, finalize Task 2.6B after user review: inspect the final source/documentation
and aggregate evidence, stage only those approved files, check the staged diff for
private data, commit with a descriptive milestone message, push to origin/main,
and verify the remote hash and clean working tree. The current correction approval
does not authorize any of those Git writes.

Then propose **Task 2.6C: Scalable Development Embedding Extraction**, extending
the existing extraction driver rather than adding a separate pipeline:

1. **Authorization and input contract.** Keep the three-eye explicit-selection
   mode as the default. Add a separate full-development mode requiring explicit
   user authorization and deliberate command-line scope/count confirmation.
   Use the same frozen split digest and approved checkpoint/transform/encoder.
   Before any pixel access, recompute eligibility from metadata and require the
   expected 230 binary-eligible development eyes from 115 patients. Check every
   patient's partition, paired eyes and fold, and stop on a count or identity
   discrepancy. Calibration, threshold-selection, final-test, segmentation-only
   and auxiliary image access stays forbidden.
2. **Compatible smoke reuse.** Separate the representation fingerprint
   (checkpoint, encoder/transform code and configuration, dependencies, numerical
   settings) from storage/extraction implementation provenance. Explicitly validate
   the three historical smoke entries against that representation contract and
   copy verified entries with their original creation provenance retained. Record
   adoption rather than pretending they were regenerated. Reject any mismatch;
   never disable version checks globally. This compatibility rule requires approval
   as part of Task 2.6C; it is not implemented by this loader correction.
3. **Bounded extraction.** Stream one configurable batch at a time; default CPU
   batch size one, four threads. Construct one frozen encoder per process, lazily
   after cache preflight. Hash the checkpoint once per process. Read/hash/decode each
   selected source once per invocation and reuse that byte snapshot for processing.
   Resume still verifies current image fingerprints unless a separately justified
   immutable-input inventory is introduced; timestamps alone are insufficient.
4. **Progress and restart.** Report aggregate processed/reused/extracted/failed
   counts, elapsed time and an explicitly estimated ETA after each batch. Keep the
   existing process lock and per-entry atomic publication; a stopped run retains
   validated completed entries. Restart does not repeat inference for reusable
   entries. Do not overwrite or prune valid historical versions.
5. **Completion contract.** Publish a complete index only after exact equality
   between expected and cached image keys, unique identity/content checks, verified
   checksums, shape/dtype/finiteness checks and patient/fold coverage. Validate the
   expected fold patient counts (24, 24, 23, 22, 22) against the frozen metadata;
   persist aggregate coverage and exclusions. Report unresolved cross-partition
   near-duplicate evidence without opening held-out pixels or claiming clearance.
6. **CPU and future GPU.** CPU remains the verified execution path. A device option
   may support a compatible existing CUDA environment, bounded batches and explicit
   transfer/precision settings. CPU/GPU and precision differences receive separate
   provenance; do not silently mix their embeddings. GPU operation must pass its
   own equivalence and memory smoke checks before a full GPU run. No dependency
   installation, medical upload or GPU availability is implied by this plan.
7. **Files and verification.** Extend `scripts/cache_retfound_embeddings.py` and
   `tests/test_retfound_cache.py`; update cache/progress/experiment documentation
   and aggregate JSON. Preserve preprocessing, encoder and splits. Add synthetic
   tests for authorization gates, expected-count mismatch, fold completeness,
   batch limits, verified adoption, interruption after several batches, duplicate
   handling, one model load and zero-inference resume. A small permitted-eye
   equivalence smoke precedes any separately authorized full execution.
8. **Resources and limitations.** Raw embedding payload is
   `230 * 1024 * 4 = 942080` bytes (about 0.90 MiB); reserve at least 10 MiB for a
   clean run's records and temporary files, with historical/quarantined versions
   counted separately. CPU batch-one peak working set was about 1.44 GiB during
   the earlier smoke; larger batches and GPU requirements must be measured.
   Prior 1.25–2.44 s/eye forwards imply about 5–10 minutes of compute for 230 eyes,
   excluding loading, validation and I/O. A provisional 10–20 minute wall-time
   budget is a planning allowance, not a benchmark, and paging can exceed it.
   Publish only aggregate counts, coverage, runtimes, memory/storage and errors.
   Cache completion remains an engineering result, not clinical validation.

Neither scalable extraction code nor a full-development run has been started.
