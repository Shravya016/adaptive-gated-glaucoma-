# Full PAPILA development embedding extraction — 2026-12-04

Experiment: `retfound_full_development_cpu_20261204`. Explicitly authorized by the
user after acceptance of Task 2.6C. Infrastructure commit
`57fc5ae7c967ebf9c4fb2b2574b2b6146f9d8173` was pushed to `origin/main`; an independent
remote query matched the exact hash and the tree was clean before extraction.
This report, aggregate evidence and Task 2.7 proposal remain uncommitted for review.

## Preflight and scope

The existing process-local PAPILA root and FundusImages folder were present.
The existing checkpoint was 3,952,489,221 bytes and matched its approved SHA-256.
The frozen split digest and all development patient/fold assignments validated.
Computational provenance matched the five-eye CPU smoke exactly, including driver,
preprocessing and encoder source, dependency versions, CPU/float32, batch two,
four threads and deterministic settings. The new Git commit did not change the
computational fingerprint. All five prior entries and source-byte hashes validated.
No provenance check was weakened or bypassed to obtain reuse.

Available RAM at preflight was 2,271,236,096 bytes (2.12 GiB), above the 2-GiB
allowance chosen using the measured 1.61-GiB smoke peak. Free disk was
24,924,495,872 bytes, above the conservative 100-MiB clean-cache allowance.
The launcher monitored resource availability every two seconds, with a stop
condition of available RAM below 128 MiB for at least ten seconds or free disk
below 32 MiB. This only monitored/terminated the authorized child invocation;
no unrelated process or user file was changed. Completed entries remain valid
through the existing atomic per-eye publication if a process is stopped.

Only 230 PAPILA classifier-development eyes were decoded, in deterministic
image-ID order. Calibration, threshold-selection, final-test, segmentation-only
and auxiliary images were not accessed. Input bytes were revalidated during
resume; no training, fine-tuning, cloud upload or new model implementation occurred.

## Actual results

| Quantity | Observed result |
|---|---:|
| Eligible / complete unique eyes | 230 / 230 |
| Unique patients | 115 |
| Previously cached eyes reused | 5 |
| Newly extracted eyes | 225 |
| Encoder instances | 1 |
| Inference calls | 113: one batch of 1, 112 batches of 2 |
| Maximum prepared images | 2 |
| Cache operation, including model load and integrity checks | 288.948484 s |
| Model load | 4.693204 s |
| Total script time, including checkpoint/provenance verification | 307.327838 s |
| Monitored process wall time, including Python startup/exit | 318.138854 s |
| New-eye throughput per cache-operation second | 0.778686 eyes/s |
| Selected-eye throughput per cache-operation second | 0.795990 eyes/s |
| New-eye throughput per total script second | 0.732117 eyes/s |
| Peak process working set | 1,718,755,328 bytes (1.60 GiB) |
| Minimum sampled available system RAM | 133,578,752 bytes (127.39 MiB) |
| Raw embedding payload | 942,080 bytes |
| All entry files: records plus NPY arrays | 1,095,200 bytes |
| Version files: entries, provenance and index | 1,112,766 bytes |
| Root files after extraction, including historical/new run reports | 1,135,061 bytes |
| Root files after resume report | 1,153,126 bytes (1.10 MiB) |

The first two nominal batches reused four eyes; the next reused one and inferred
one, hence the single size-one forward. All remaining forwards had size two.
Checkpoint hashing occurs once in the CLI's provenance construction; the encoder
loads once on the first missing batch. The unchanged implementation and accepted
call-count test establish this path; no extra checkpoint hash was inserted inside
the batch loop. The separate preflight process hashed once independently.

Available system memory briefly sampled below the 128-MiB floor, but did not meet
the sustained-stop condition. No resource stop, allocation failure, corruption,
repair or interruption occurred. This was a memory-constrained run; its success
does not justify increasing batch size. Available RAM at the end was 1,622,437,888
bytes. Resource figures are observed snapshots, not guarantees on another machine.
Two-second monitoring can miss short RSS peaks; use the process high-water mark
above for peak memory. The total timing differs from cache-operation timing
because hashing/provenance and startup are measured separately.

## Independent completeness and resume

An independent verifier read frozen CSV metadata and compared exact sets and order
with the complete index and on-disk entry directories. It did not call production
`load_entry` or model inference. Each NPY was read into a capped byte buffer,
checksum verified, header/version/length/shape/dtype validated, and exactly 4096
payload bytes independently decoded with `numpy.frombuffer`. NumPy pickle loading
was not used. It checked source/provenance digests and each record's canonical
identity against the corresponding frozen row. Results before and after resume:

- 230 unique eligible eyes, 115 patients with paired eyes and consistent folds.
- Eye coverage by folds 0–4: **48,48,46,44,44**; patient coverage: **24,24,23,22,22**.
- 230 checksum, exact `(1024,)`, float32 and finite-value checks passed.
- 230 unique source-byte hashes, decoded-pixel hashes and embedding-payload hashes.
- Zero missing, duplicate, unexpected, corrupted or forbidden-partition entries.
- Exact index-to-directory and record-to-file correspondence; no pending artifacts
  or quarantine; every directory contained exactly its record and embedding.
- The original five entries were byte-identical to their preflight inventory.

Resume invoked the same CLI main with the same arguments and computational
provenance, with `FrozenRETFoundEncoder` patched to raise if constructed. It
revalidated all 230 input images and reused all entries: **zero extracted, zero
encoder instances, zero forwards**. Cache validation took **28.776751 s**; total
script time **33.095773 s**; process wall time **42.153941 s**. Peak working set
was **463,609,856 bytes**. A second independent audit verified every entry file
remained byte-identical to the inventory taken before resume. No actual cached
medical embedding was intentionally corrupted for verification.

The aggregate JSON is `results/metrics/retfound_full_development.json`. It contains
configuration, computational hashes, commit, preflight, both runs, monitoring,
independent audits, coverage, throughput and limitations. It contains no patient
IDs, input/image fingerprints, absolute private paths or numerical embeddings.
The private baseline inventory, detailed run reports and logs remain Git-ignored.
Existing 57-cache/93-regression/17-encoder results and their 17 regression
exclusions remain accepted evidence for the unchanged source; these suites were
not rerun during source-unchanged finalization/extraction. The bounded loader and
all 12 correction tests were compared unchanged against the accepted revision.

## Reproduction

Set `PAPILA_ROOT` only in the current process to the existing authorized local
folder containing FundusImages. Keep actual paths and IDs out of tracked files.
The executed extraction command (also the ordinary resume command) is:

```powershell
.\.venv\Scripts\python.exe -B scripts/cache_retfound_embeddings.py --authorize-full-development --cache-root results/local/retfound_cache/task26c_development --threads 4 --batch-size 2
```

Do not change the checkpoint, source, dependencies, device, batch or threads to
force reuse. A computational change must create a separate version. Repeating
this command is still a data-access operation requiring authorization in its
context; it is not standing permission for future automatic runs.

The constructor-prohibited full resume can be reproduced without modifying source:

```powershell
@'
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path('scripts').resolve()))
import cache_retfound_embeddings as c
sys.argv = ['cache_retfound_embeddings.py', '--authorize-full-development',
            '--cache-root', 'results/local/retfound_cache/task26c_development',
            '--threads', '4', '--batch-size', '2']
with patch('models.retfound.FrozenRETFoundEncoder',
           side_effect=AssertionError('Resume attempted encoder construction')):
    c.main()
'@ | .\.venv\Scripts\python.exe -B -
```

The independent audit used in this workspace is preserved at
`outputs/retfound_cache_review/audit_full_cache.py`; its source SHA-256 is recorded
in the aggregate report. That ignored local script also compares the preflight
five-entry inventory and before/after-resume file inventory. Those private
inventories are intentionally not distributed. For a clean checkout with the
locally retained cache, this self-contained equivalent core audit checks current
completeness without accessing images, patient tables beyond the frozen split,
or a model:

```powershell
@'
import collections, csv, hashlib, io, json
from pathlib import Path
import numpy as np
def h(b): return hashlib.sha256(b).hexdigest()
def canon(v): return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def read(p,limit):
    assert not p.is_symlink()
    with p.open('rb') as f: b=f.read(limit+1)
    assert len(b)<=limit
    return b
e=json.loads(Path('results/metrics/retfound_full_development.json').read_text())
p=e['provenance']; version=h(canon(p))
d=Path('results/local/retfound_cache/task26c_development')/version
assert not d.is_symlink() and not (d/'entries').is_symlink()
assert json.loads(read(d/'provenance.json',65536))==p
for name,expected in p['source_sha256'].items():
    assert h(Path(name).read_bytes().replace(b'\r\n',b'\n'))==expected
raw=Path('results/local/unified_splits.csv').read_bytes(); assert h(raw)==p['split_sha256']
rows=sorted((r for r in csv.DictReader(io.StringIO(raw.decode()))
             if r['dataset']=='papila' and r['partition']=='classifier_development'),key=lambda r:r['image_id'])
assert len(rows)==230 and len({r['image_id'] for r in rows})==230
groups=collections.defaultdict(list)
for r in rows:
    assert r['included_in_classifier_development'].lower()=='true'
    assert r['clinical_diagnosis'] in {'healthy','glaucoma'} and not r['duplicate_group']
    groups[r['patient_group']].append(r)
assert len(groups)==115
for group in groups.values():
    assert len(group)==2 and {r['laterality'] for r in group}=={'OD','OS'}
    assert len({r['cv_fold'] for r in group})==1
assert dict(collections.Counter(r['cv_fold'] for r in rows))=={'0':48,'1':48,'2':46,'3':44,'4':44}
assert dict(collections.Counter(g[0]['cv_fold'] for g in groups.values()))=={'0':24,'1':24,'2':23,'3':22,'4':22}
idx=json.loads(read(d/'index.json',1024**2))
assert idx['complete'] and idx['scope']=='full_development' and idx['version']==version
assert idx['schema']==p['schema'] and idx['coverage']==e['independent_audit_after_resume']['coverage']
keys=idx['entries']; assert len(keys)==len(set(keys))==230
assert set(keys)=={x.name for x in (d/'entries').iterdir()}
assert not list(d.rglob('.pending-*')) and not (d/'quarantine').exists()
fields=('dataset','image_id','patient_group','partition','cv_fold','laterality')
assert idx['expected_selection_sha256']==h(canon([{k:r[k] for k in fields} for r in rows]))
byte_hashes=set(); pixel_hashes=set(); vector_hashes=set()
for row,key in zip(rows,keys):
    assert len(key)==64 and all(x in '0123456789abcdef' for x in key)
    entry=d/'entries'/key; assert not entry.is_symlink()
    assert {x.name for x in entry.iterdir()}=={'record.json','embedding.npy'}
    record=json.loads(read(entry/'record.json',65536)); identity=record['identity']
    assert set(identity)==set(fields)|{'input_sha256','decoded_rgb_sha256'}
    assert h(canon(identity))==key and all(identity[k]==row[k] for k in fields)
    assert record['version']==version and record['shape']==[1024] and record['dtype']=='float32'
    assert record['inference_batch_size'] in (1,2)
    b=read(entry/'embedding.npy',5132); assert h(b)==record['embedding_sha256']
    assert b[:6]==b'\x93NUMPY' and tuple(b[6:8]) in {(1,0),(2,0)}
    prefix=10 if b[6]==1 else 12; length=int.from_bytes(b[8:prefix],'little')
    assert 0<length<=1024 and len(b)==prefix+length+4096
    f=io.BytesIO(b); f.seek(8)
    reader=np.lib.format.read_array_header_1_0 if b[6]==1 else np.lib.format.read_array_header_2_0
    shape,order,dtype=reader(f,max_header_size=1024)
    assert shape==(1024,) and dtype.str=='<f4' and f.tell()==prefix+length
    v=np.frombuffer(b,dtype='<f4',count=1024,offset=f.tell()); assert np.isfinite(v).all()
    byte_hashes.add(identity['input_sha256']); pixel_hashes.add(identity['decoded_rgb_sha256'])
    vector_hashes.add(h(b[f.tell():]))
assert len(byte_hashes)==len(pixel_hashes)==len(vector_hashes)==230
print('PASS: 230 unique finite float32 embeddings, 115 paired patients, all folds, checksums and exact index/file correspondence')
'@ | .\.venv\Scripts\python.exe -B -
```

## Limitations and next step

This verifies extraction/storage correctness, not glaucoma classification
performance or clinical validity. Exact byte/pixel duplicate checks passed within
development; near-duplicate and cross-partition clearance remain unresolved.
No held-out images were opened to investigate overlap. The locally verified
checkpoint SHA is not an independently authenticated publisher checksum. GPU,
Linux execution and filesystem power-loss durability remain untested. Memory
pressure warrants caution before any larger-batch or parallel model work.

Next is review of this uncommitted evidence and the bounded
`TASK_2_7_PROPOSAL.md`. The first proposed implementation is a frozen spatial-token
adapter with synthetic verification. Decoder training, full GPU experiments and
medical-data cloud processing each require later explicit approval.
