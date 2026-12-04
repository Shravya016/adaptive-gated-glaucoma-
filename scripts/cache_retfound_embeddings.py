"""Bounded, local-only PAPILA development cache. See docs/RETFOUND_CACHE.md.

Default: an explicit local selection of at most three eyes. Full development
requires --authorize-full-development; --verify-five is a bounded batch check.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from collections import Counter
import csv
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
import tokenize
import uuid

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data.retfound_preprocess import preprocess_retfound, IMAGENET_MEAN, IMAGENET_STD

SPLIT_SHA256 = '8e7e82e08975a12b5a96dc2616ba350aedac699a0626105f03fbb1dd580d53f0'
CHECKPOINT_SHA256 = 'e1e4f66a1b792eeb6e2efaf158f33be35c8255f36b3d17ed67cd5129da246485'
SCHEMA = 'retfound-development-cache-v2'
MAX_EYES = 3
MAX_BATCH_SIZE = 8
EXPECTED_DEVELOPMENT_EYES = 230
EXPECTED_DEVELOPMENT_PATIENTS = 115
EXPECTED_FOLD_PATIENTS = {'0': 24, '1': 24, '2': 23, '3': 22, '4': 22}
MAX_NPY_HEADER_BYTES = 1024
EMBEDDING_PAYLOAD_BYTES = 1024 * 4
# NPY v2 has the largest supported prefix: magic/version + uint32 length.
MAX_NPY_FILE_BYTES = 12 + MAX_NPY_HEADER_BYTES + EMBEDDING_PAYLOAD_BYTES


class CacheError(ValueError):
    """Fail-closed selection, provenance or cache-integrity failure."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def source_sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def coverage(rows):
    patients = {r['patient_group']: r['cv_fold'] for r in rows}
    return {'eyes': len(rows), 'patients': len(patients),
            'eyes_by_fold': dict(sorted(Counter(r['cv_fold'] for r in rows).items())),
            'patients_by_fold': dict(sorted(Counter(patients.values()).items()))}


def validate_selection(split_path, selected, expected_sha=SPLIT_SHA256, *,
                       scope='smoke', authorize_full_development=False):
    """Read frozen assignment metadata only. Never opens a dataset image."""
    if scope not in {'smoke', 'verify_five', 'full_development'}:
        raise CacheError('Unknown extraction scope')
    if scope == 'full_development':
        if authorize_full_development is not True or selected is not None:
            raise CacheError('Full development requires explicit authorization and no subset')
    else:
        limit = 5 if scope == 'verify_five' else MAX_EYES
        if (not isinstance(selected, list) or not 1 <= len(selected) <= limit
                or any(not isinstance(x, str) for x in selected)
                or len(set(selected)) != len(selected)
                or (scope == 'verify_five' and len(selected) != 5)):
            raise CacheError('Invalid explicit selection for the requested bounded scope')
    raw = Path(split_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise CacheError('Frozen split SHA-256 mismatch')
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8'))))
    required = {'dataset', 'image_id', 'patient_group', 'partition', 'cv_fold',
                'laterality', 'duplicate_group', 'included_in_classifier_development',
                'clinical_diagnosis'}
    if not rows or not required <= rows[0].keys():
        raise CacheError('Missing split schema fields')
    keys, patients, papila = set(), {}, {}
    for row in rows:
        key = (row['dataset'], row['image_id'])
        if key in keys:
            raise CacheError('Duplicate split key')
        keys.add(key)
        if row['dataset'] != 'papila':
            continue  # no auxiliary dataset access
        match = re.fullmatch(r'RET(\d{3})(OD|OS)', row['image_id'])
        if (not match or row['patient_group'] != str(int(match[1]))
                or row['laterality'] != match[2]):
            raise CacheError('Invalid PAPILA patient/eye identity')
        patients.setdefault(row['patient_group'], []).append(row)
        papila[row['image_id']] = row
    for eyes in patients.values():
        if (len(eyes) != 2 or {r['laterality'] for r in eyes} != {'OD', 'OS'}
                or len({(r['partition'], r['cv_fold']) for r in eyes}) != 1):
            raise CacheError('Patient crosses partition/fold or lacks paired eyes')
        if eyes[0]['partition'] == 'classifier_development':
            if eyes[0]['cv_fold'] not in {'0', '1', '2', '3', '4'}:
                raise CacheError('Invalid development fold')
    if scope != 'smoke':
        development = [r for r in papila.values() if r['partition'] == 'classifier_development']
        counts = coverage(development)
        if (counts['eyes'] != EXPECTED_DEVELOPMENT_EYES
                or counts['patients'] != EXPECTED_DEVELOPMENT_PATIENTS
                or counts['patients_by_fold'] != EXPECTED_FOLD_PATIENTS
                or counts['eyes_by_fold'] != {k:2*v for k,v in EXPECTED_FOLD_PATIENTS.items()}
                or any(r['included_in_classifier_development'].lower() != 'true'
                       or r['clinical_diagnosis'] not in {'healthy','glaucoma'}
                       or r['duplicate_group'] for r in development)):
            raise CacheError('Expected 230 eligible development eyes / 115 patients and frozen fold coverage')
        if scope == 'full_development':
            selected = [r['image_id'] for r in development]
    chosen = []
    for image_id in sorted(selected):
        row = papila.get(image_id)
        if (row is None or row['partition'] != 'classifier_development'
                or row['included_in_classifier_development'].lower() != 'true'
                or row['clinical_diagnosis'] not in {'healthy', 'glaucoma'}
                or row['duplicate_group']):
            raise CacheError('Selection contains forbidden, ineligible or duplicate row')
        chosen.append({k: row[k] for k in ('dataset', 'image_id', 'patient_group',
                                         'partition', 'cv_fold', 'laterality')})
    return chosen


def computational_provenance(checkpoint, threads, batch_size=1):
    if threads < 1 or type(batch_size) is not int or not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise CacheError('threads must be positive; batch size must be 1..8')
    if file_sha(checkpoint) != CHECKPOINT_SHA256:
        raise CacheError('Checkpoint SHA-256 mismatch')
    return {
        'schema': SCHEMA, 'checkpoint_sha256': CHECKPOINT_SHA256,
        'split_sha256': SPLIT_SHA256, 'split_seed': 20261129,
        'encoder': 'Nature-CFP-MAE-ViT-L16-224-1024',
        'pooling': 'pretrained-token-LayerNorm-then-CLS',
        'preprocessing': {'version': 'retfound_fullframe_pad224_imagenet_v1',
                          'size': 224, 'padding': 'black-square-extra-right-bottom',
                          'resize': 'Pillow-bicubic', 'mean': list(IMAGENET_MEAN),
                          'std': list(IMAGENET_STD), 'scale': 255, 'exif_rotate': False},
        'source_sha256': {p: source_sha(ROOT / p) for p in (
            'src/data/retfound_preprocess.py', 'src/models/retfound.py',
            'scripts/cache_retfound_embeddings.py')},
        'dependencies': {p: importlib.metadata.version(p) for p in (
            'numpy', 'Pillow', 'torch', 'torchvision', 'timm')},
        'python': platform.python_version(), 'system': platform.system(),
        'machine': platform.machine(), 'processor': platform.processor(),
        'device': 'cpu', 'precision': 'float32', 'embedding_dtype': 'float32',
        'embedding_dim': 1024, 'batch_size': batch_size, 'threads': threads,
        'deterministic_algorithms': True, 'autocast': False,
        'matmul_precision': 'highest', 'seed': 20261204, 'degradation': 'none',
    }


@contextmanager
def writer_lock(root):
    """OS-released lock survives process death without unsafe stale-lock deletion."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.writer.lock').open('a+b') as handle:
        if handle.seek(0, 2) == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise CacheError('Another writer holds the cache lock') from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def atomic_json(path, value):
    temporary = path.with_name('.pending-' + uuid.uuid4().hex)
    with temporary.open('xb') as handle:
        handle.write(canonical(value) + b'\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def validate_embedding(array):
    if (not isinstance(array, np.ndarray) or array.shape != (1024,)
            or array.dtype != np.dtype('float32') or not np.isfinite(array).all()):
        raise CacheError('Embedding must be finite float32[1024]')
    return array


def read_bounded(path, limit):
    """One capped read, independent of mutable filesystem size metadata."""
    with path.open('rb') as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise CacheError('Oversized cache file')
    return data


def validate_npy_structure(data):
    """Validate an immutable byte snapshot before any numerical allocation."""
    if len(data) < 8 or data[:6] != b'\x93NUMPY':
        raise CacheError('Invalid NPY magic/version prefix')
    version = tuple(data[6:8])
    readers = {(1, 0): (2, np.lib.format.read_array_header_1_0),
               (2, 0): (4, np.lib.format.read_array_header_2_0)}
    if version not in readers:
        raise CacheError('Unsupported NPY format version')
    length_bytes, reader = readers[version]
    prefix = 8 + length_bytes
    if len(data) < prefix:
        raise CacheError('Truncated NPY length field')
    header_length = int.from_bytes(data[8:prefix], 'little')
    if not 0 < header_length <= MAX_NPY_HEADER_BYTES:
        raise CacheError('Invalid or oversized NPY header length')
    payload_offset = prefix + header_length
    if len(data) != payload_offset + EMBEDDING_PAYLOAD_BYTES:
        raise CacheError('NPY must contain exactly 4096 payload bytes')
    # Only invoke NumPy's established literal header parser after prefix/length
    # bounds. No numerical array is read or allocated by these header readers.
    stream = io.BytesIO(data)
    stream.seek(8)
    shape, _fortran_order, dtype = reader(stream, max_header_size=MAX_NPY_HEADER_BYTES)
    if (stream.tell() != payload_offset or shape != (1024,)
            or dtype.hasobject or dtype.fields is not None or dtype.subdtype is not None
            or dtype.str != '<f4'):
        raise CacheError('NPY requires shape (1024,) and little-endian float32')


def load_entry(path, expected_identity, version):
    """Load bounded non-pickle storage and verify record/data identity."""
    try:
        if path.is_symlink() or any(p.is_symlink() for p in path.iterdir()):
            raise CacheError('Symlink in cache entry')
        record_path, array_path = path / 'record.json', path / 'embedding.npy'
        record = json.loads(read_bounded(record_path, 65536))
        if (record['identity'] != expected_identity or record['version'] != version
                or record.get('shape') != [1024] or record.get('dtype') != 'float32'):
            raise CacheError('Cache identity/provenance mismatch')
        data = read_bounded(array_path, MAX_NPY_FILE_BYTES)
        if hashlib.sha256(data).hexdigest() != record['embedding_sha256']:
            raise CacheError('Embedding checksum mismatch')
        validate_npy_structure(data)
        # Checksum, header validation and numerical loading see identical bytes,
        # even if the original path changes after the single bounded read.
        array = np.load(io.BytesIO(data), allow_pickle=False,
                        max_header_size=MAX_NPY_HEADER_BYTES)
        return validate_embedding(array)
    except (OSError, ValueError, KeyError, TypeError, EOFError, OverflowError,
            SyntaxError, tokenize.TokenError) as exc:
        raise CacheError('Corrupt or incompatible cache entry') from exc


def read_selected(root, row):
    """Read only the selected eye, once; hash and decode the same bytes."""
    root = Path(root).resolve()
    path = root / 'FundusImages' / (row['image_id'] + '.jpg')
    if not path.resolve().is_relative_to(root):
        raise CacheError('Image resolves outside approved dataset root')
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        if image.mode != 'RGB':
            raise CacheError('Selected image must decode as RGB')
        image.load()
        pixel_digest = hashlib.sha256(canonical(list(image.size)) + image.tobytes()).hexdigest()
        tensor = preprocess_retfound(image, row['laterality']).unsqueeze(0)
    identity = dict(row, input_sha256=hashlib.sha256(raw).hexdigest(),
                    decoded_rgb_sha256=pixel_digest)
    return identity, tensor


def quarantine(path, root):
    target = root / 'quarantine'
    target.mkdir(exist_ok=True)
    path.rename(target / (path.name + '-' + uuid.uuid4().hex))


def verify_completeness(directory, rows, identities, version):
    """Check an exact selection, reading one bounded cached vector at a time."""
    if len(rows) != len(identities) or len({digest(i) for i in identities}) != len(rows):
        raise CacheError('Incomplete or duplicate cache selection')
    for row, identity in zip(rows, identities):
        if any(identity.get(k) != v for k,v in row.items()):
            raise CacheError('Cache patient/fold/selection mismatch')
        load_entry(directory/'entries'/digest(identity), identity, version)
    return coverage(rows)


def run_cache(*, split_path, selected, dataset_root, cache_root, provenance,
              encoder_factory, run_metadata=None, expected_split_sha=SPLIT_SHA256,
              repair_corrupt=False, fault=None, batch_size=1, scope='smoke',
              authorize_full_development=False, progress=None):
    """Stream bounded batches and atomically publish each completed eye.

    All selected rows are authorized before any image access. Completed entries
    are immutable directories; the index is a reconstructible view, not authority.
    """
    started = time.perf_counter()
    if type(batch_size) is not int or not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise CacheError('Batch size must be an integer in 1..8')
    rows = validate_selection(split_path, selected, expected_split_sha, scope=scope,
                              authorize_full_development=authorize_full_development)
    if provenance.get('schema') != SCHEMA or provenance.get('split_sha256') != expected_split_sha:
        raise CacheError('Provenance does not match cache schema/frozen split')
    if provenance.get('batch_size',batch_size) != batch_size:
        raise CacheError('Batch size does not match computational provenance')
    version = digest(provenance)
    root = Path(cache_root)
    stats = {'selected': len(rows), 'extracted': 0, 'reused': 0, 'encoder_calls': 0,
             'repaired': 0, 'interrupted_artifacts_quarantined': 0,
             'corrupt_indexes_rebuilt': 0, 'version': version,
             'inference_batch_sizes': [], 'max_prepared_images': 0}
    with writer_lock(root):
        directory = root / version
        directory.mkdir(exist_ok=True)
        if directory.is_symlink():
            raise CacheError('Symlink cache version')
        # A crash during the first provenance write leaves only a temporary file.
        for pending in directory.glob('.pending-*'):
            quarantine(pending, directory)
            stats['interrupted_artifacts_quarantined'] += 1
        manifest = directory / 'provenance.json'
        if manifest.is_symlink():
            raise CacheError('Symlink provenance manifest')
        if manifest.exists():
            try:
                if json.loads(manifest.read_text(encoding='utf-8')) != provenance:
                    raise CacheError('Stale provenance in version directory')
            except (OSError, ValueError) as exc:
                raise CacheError('Invalid provenance manifest') from exc
        else:
            # Do not adopt entries without their original provenance authority.
            if any(p.name != 'quarantine' for p in directory.iterdir()):
                raise CacheError('Missing provenance in nonempty version')
            atomic_json(manifest, provenance)
        entries = directory / 'entries'
        entries.mkdir(exist_ok=True)
        if entries.is_symlink():
            raise CacheError('Symlink cache entries')
        for pending in entries.glob('.pending-*'):
            quarantine(pending, directory)
            stats['interrupted_artifacts_quarantined'] += 1
        index = directory / 'index.json'
        if index.is_symlink():
            raise CacheError('Symlink index')
        if index.exists():
            try:
                old = json.loads(index.read_text(encoding='utf-8'))
                if (old['schema'] != SCHEMA or old['version'] != version
                        or not isinstance(old['complete'],bool) or not isinstance(old['entries'], list)
                        or len(set(old['entries'])) != len(old['entries'])
                        or any(not isinstance(k, str) or not re.fullmatch('[a-f0-9]{64}', k)
                               for k in old['entries'])):
                    raise CacheError('Invalid index')
            except (OSError, ValueError, KeyError, TypeError):
                quarantine(index, directory)
                stats['corrupt_indexes_rebuilt'] += 1
        index_base = {'schema':SCHEMA, 'version':version, 'scope':scope,
                      'expected_selection_sha256':digest(rows), 'run_metadata':run_metadata or {}}
        atomic_json(index, dict(index_base, entries=[], complete=False))
        fingerprints = {'input_sha256':{}, 'decoded_rgb_sha256':{}}
        def register(identity):
            for field, seen in fingerprints.items():
                previous = seen.get(identity[field])
                if previous is not None and previous != identity['image_id']:
                    raise CacheError('Duplicate image content')
                seen[identity[field]] = identity['image_id']
        # Check committed entries too, including earlier explicit selections.
        for existing in entries.iterdir():
            if (existing.is_symlink() or not existing.is_dir()
                    or not re.fullmatch('[a-f0-9]{64}', existing.name)):
                raise CacheError('Unexpected cache entry')
            try:
                if (existing / 'record.json').is_symlink():
                    raise CacheError('Symlink entry record')
                record = json.loads(read_bounded(existing / 'record.json', 65536))
                identity = record['identity']
                if digest(identity) != existing.name:
                    raise CacheError('Entry key mismatch')
                load_entry(existing, identity, version)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                if not repair_corrupt:
                    raise CacheError('Corruption found; explicit repair required') from exc
                quarantine(existing, directory)
                stats['repaired'] += 1
                continue
            register(identity)
        encoder = None
        selected_entries = []
        identities = []  # scalar metadata only; image tensors never accumulate here
        # Preserve all-before-inference duplicate checks for the legacy <=3-eye
        # smoke scope. Scalable scopes retain only one image batch at a time.
        smoke_inputs = [read_selected(dataset_root,row) for row in rows] if scope == 'smoke' else None
        if smoke_inputs:
            for identity,_ in smoke_inputs: register(identity)
            stats['max_prepared_images'] = len(smoke_inputs)
        for start in range(0,len(rows),batch_size):
            prepared = (smoke_inputs[start:start+batch_size] if smoke_inputs is not None else
                        [read_selected(dataset_root,row) for row in rows[start:start+batch_size]])
            stats['max_prepared_images'] = max(stats['max_prepared_images'],len(prepared))
            missing = []
            for identity,tensor in prepared:
                register(identity)
                key = digest(identity)
                if (entries/key).exists():
                    load_entry(entries/key,identity,version)
                    stats['reused'] += 1
                else:
                    missing.append((identity,tensor))
            if missing:
                if encoder is None:
                    encoder = encoder_factory()
                output = encoder(torch.cat([tensor for _,tensor in missing],dim=0))
                stats['encoder_calls'] += 1
                stats['inference_batch_sizes'].append(len(missing))
                if not isinstance(output,np.ndarray) or output.shape != (len(missing),1024):
                    raise CacheError('Encoder output must be float32[B,1024]')
                # Validate the whole batch before publishing any of its eyes.
                for array in output: validate_embedding(array)
                for (identity,_),array in zip(missing,output):
                    pending = entries / ('.pending-' + uuid.uuid4().hex)
                    pending.mkdir()
                    with (pending / 'embedding.npy').open('xb') as handle:
                        np.save(handle, array, allow_pickle=False)
                        handle.flush()
                        os.fsync(handle.fileno())
                    if fault: fault('after_array')
                    record = {'version':version, 'identity':identity,
                              'embedding_sha256':file_sha(pending/'embedding.npy'),
                              'shape':[1024], 'dtype':'float32', 'inference_batch_size':len(missing)}
                    atomic_json(pending/'record.json',record)
                    load_entry(pending,identity,version)
                    pending.rename(entries/digest(identity))
                    stats['extracted'] += 1
                    if fault: fault('after_publish')
                del output
            identities.extend(identity for identity,_ in prepared)
            selected_entries.extend(digest(identity) for identity,_ in prepared)
            del prepared, missing
            if progress:
                processed = stats['extracted']+stats['reused']
                elapsed = time.perf_counter()-started
                progress({'processed':processed,'total':len(rows),'extracted':stats['extracted'],
                          'reused':stats['reused'],'elapsed_seconds':elapsed,
                          'estimated_remaining_seconds':elapsed*(len(rows)-processed)/processed})
        stats['coverage'] = verify_completeness(directory,rows,identities,version)
        # This index represents this explicit selection. Entries remain immutable.
        atomic_json(index, dict(index_base, entries=selected_entries, complete=True,
                               coverage=stats['coverage']))
        stats['seconds'] = time.perf_counter() - started
        stats['selected_entry_keys'] = selected_entries  # local report only
        stats['storage_bytes'] = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
        stats['embedding_payload_bytes'] = len(rows) * 1024 * 4
    return stats


def require_private_output(path):
    path = Path(path).resolve()
    if not path.is_relative_to((ROOT / 'results/local/retfound_cache').resolve()):
        raise CacheError('Cache output must stay under results/local/retfound_cache')
    probe = path / 'probe.npy'
    if subprocess.run(['git', 'check-ignore', '-q', str(probe)], cwd=ROOT).returncode:
        raise CacheError('Cache output is not Git-ignored')
    if subprocess.check_output(['git', 'ls-files', '--', str(path)], cwd=ROOT).strip():
        raise CacheError('Cache output contains tracked files')
    return path


def memory():
    try:
        import psutil
        info = psutil.Process().memory_info()
        return {'rss_bytes': info.rss, 'peak_rss_bytes': getattr(info, 'peak_wset', None),
                'available_ram_bytes': psutil.virtual_memory().available}
    except ImportError:
        return {'unavailable': 'optional psutil absent'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection_group = parser.add_mutually_exclusive_group(required=True)
    selection_group.add_argument('--selection', type=Path, help='Ignored JSON list; default limit three eyes')
    selection_group.add_argument('--authorize-full-development', action='store_true',
                                 help='Explicitly authorize all 230 eligible development eyes')
    parser.add_argument('--dataset-root', type=Path, default=os.environ.get('PAPILA_ROOT'))
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'checkpoints/retfound/RETFound_mae_natureCFP.pth')
    parser.add_argument('--cache-root', type=Path, default=ROOT/'results/local/retfound_cache')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-size',type=int,default=1,choices=range(1,MAX_BATCH_SIZE+1))
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--smoke', action='store_true', help='Exactly three eyes; direct comparison and zero-call resume')
    checks.add_argument('--verify-five', action='store_true',
                        help='Exactly five explicit development eyes, batch two, compared against batch one')
    parser.add_argument('--repair-corrupt', action='store_true', help='Quarantine corrupt entries before recomputing selected ones')
    args = parser.parse_args()
    started = time.perf_counter()
    split = ROOT / 'results/local/unified_splits.csv'
    if args.authorize_full_development and (args.smoke or args.verify_five):
        parser.error('Full-development mode cannot be combined with bounded verification')
    if args.verify_five and args.batch_size != 2:
        parser.error('--verify-five requires --batch-size 2')
    selected = None
    if args.selection:
        selection_path = args.selection.resolve()
        if (not selection_path.is_relative_to((ROOT/'results/local').resolve())
                or subprocess.run(['git','check-ignore','-q',str(selection_path)],cwd=ROOT).returncode
                or subprocess.check_output(['git','ls-files','--',str(selection_path)],cwd=ROOT).strip()):
            parser.error('Selection must be an untracked, Git-ignored file under results/local')
        selected = json.loads(args.selection.read_text(encoding='utf-8'))
    scope = 'full_development' if args.authorize_full_development else ('verify_five' if args.verify_five else 'smoke')
    rows = validate_selection(split,selected,scope=scope,
                              authorize_full_development=args.authorize_full_development)
    if args.smoke and len(rows) != 3:
        parser.error('--smoke requires exactly three explicit development eyes')
    if args.dataset_root is None:
        parser.error('set PAPILA_ROOT or supply --dataset-root')
    root = require_private_output(args.cache_root)
    provenance = computational_provenance(args.checkpoint, args.threads, args.batch_size)
    torch.set_num_threads(args.threads)
    torch.manual_seed(20261204)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    model = None
    loads = 0
    load_seconds = 0.0
    def factory():
        nonlocal model, loads, load_seconds
        if model is None:
            from models.retfound import FrozenRETFoundEncoder
            before = time.perf_counter()
            model = FrozenRETFoundEncoder(args.checkpoint)
            load_seconds = time.perf_counter() - before
            loads += 1
        return lambda x: model(x).numpy()
    run_metadata = {'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                    'computational_sources': provenance['source_sha256']}
    before_memory = memory()
    arguments = dict(split_path=split, selected=selected, dataset_root=args.dataset_root,
                     cache_root=root, provenance=provenance, encoder_factory=factory,
                     run_metadata=run_metadata, batch_size=args.batch_size, scope=scope,
                     authorize_full_development=args.authorize_full_development)
    def progress(update):
        print(json.dumps({'progress':update}),file=sys.stderr,flush=True)
    first = run_cache(**arguments, repair_corrupt=args.repair_corrupt, progress=progress)
    report = {'schema': SCHEMA, 'provenance': provenance, 'run_metadata': run_metadata,
              'first': first, 'memory_before': before_memory}
    if args.smoke or args.verify_five:
        direct = factory()
        differences = []
        before = time.perf_counter()
        for row in rows:
            identity, tensor = read_selected(args.dataset_root, row)
            cached = load_entry(root / first['version'] / 'entries' / digest(identity), identity, first['version'])
            reference = validate_embedding(direct(tensor)[0])
            np.testing.assert_allclose(cached, reference, rtol=1e-5, atol=1e-6)
            differences.append(float(np.max(np.abs(cached - reference))))
        report['direct_comparison'] = {'calls':len(rows), 'seconds': time.perf_counter()-before,
                                       'max_abs_difference':max(differences), 'rtol':1e-5, 'atol':1e-6,
                                       'last_eye_max_abs_difference':differences[-1],
                                       'partial_final_batch_verified':len(rows)%args.batch_size != 0}
        def forbidden_factory():
            raise AssertionError('Resume must not construct or invoke an encoder')
        report['resume'] = run_cache(**dict(arguments, encoder_factory=forbidden_factory))
        if report['resume']['encoder_calls'] or report['resume']['reused'] != len(rows):
            raise CacheError('Resume did not reuse the complete explicit selection')
    report.update(model_instances=loads, model_load_seconds=load_seconds,
                  memory_after=memory(), total_seconds=time.perf_counter()-started,
                  disk_free_bytes=shutil.disk_usage(root).free, status='passed')
    # Preserve each run report, including failures' artifacts, without overwriting history.
    destination = root / ('run-' + uuid.uuid4().hex + '.json')
    atomic_json(destination, report)
    public = {k: report[k] for k in ('status', 'model_instances', 'model_load_seconds',
                                    'memory_before', 'memory_after', 'total_seconds', 'disk_free_bytes')}
    public['first'] = {k:v for k,v in first.items() if k not in {'version','selected_entry_keys'}}
    if args.smoke or args.verify_five:
        public['direct_comparison'] = report['direct_comparison']
        public['resume'] = {k:v for k,v in report['resume'].items() if k not in {'version','selected_entry_keys'}}
    public['storage_bytes_including_run_reports'] = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    print(json.dumps(public, indent=2))


if __name__ == '__main__':
    main()
