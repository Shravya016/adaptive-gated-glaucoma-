"""Bounded CPU actual-checkpoint verification on one generated RGB image only.

No dataset arguments, image loading, optimizer, cloud access or cache writes.
Creates aggregate evidence at a new output path; refuses to overwrite evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data.retfound_preprocess import preprocess_retfound
from models.retfound import DEFAULT_CHECKPOINT, FrozenRETFoundEncoder
from models.retfound_spatial import FrozenRETFoundSpatialAdapter
from models.retfound_segmentation import RETFoundSegmentationDecoder, FrozenRETFoundSegmenter

EXPECTED_SHA256 = 'e1e4f66a1b792eeb6e2efaf158f33be35c8255f36b3d17ed67cd5129da246485'
MIN_START_RAM = 1536 * 1024**2
MIN_RUNNING_RAM = 256 * 1024**2


class ResourceMonitor:
    """Sample every 100 ms; checks stop work between calls/transformer blocks."""

    def __init__(self):
        self.minimum_available = psutil.virtual_memory().available
        self.peak_rss = 0
        self.low_memory = threading.Event()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def sample(self):
        available = psutil.virtual_memory().available
        self.minimum_available = min(self.minimum_available, available)
        self.peak_rss = max(self.peak_rss, psutil.Process().memory_info().rss)
        if available < MIN_RUNNING_RAM:
            self.low_memory.set()

    def _run(self):
        while not self.done.wait(.1):
            self.sample()

    def check(self, *unused):
        self.sample()
        if self.low_memory.is_set():
            raise MemoryError('Available memory below the bounded verification guard')


def verify(checkpoint: Path, report: dict, monitor: ResourceMonitor) -> None:
    if psutil.virtual_memory().available < MIN_START_RAM:
        raise MemoryError('Insufficient starting RAM for one frozen encoder')
    if not checkpoint.is_file():
        raise FileNotFoundError('Expected local checkpoint is unavailable')
    before = checkpoint.stat()
    start = time.perf_counter()
    digest = hashlib.sha256()
    with checkpoint.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b''):
            monitor.check()
            digest.update(block)
    report['checkpoint_hash_seconds'] = time.perf_counter() - start
    report['checkpoint_sha256'] = digest.hexdigest()
    report['checkpoint_bytes'] = before.st_size
    report['checkpoint_hash_calls'] = 1
    if digest.hexdigest() != EXPECTED_SHA256:
        raise ValueError('Checkpoint does not match the accepted local identity')
    monitor.check()
    start = time.perf_counter()
    encoder = FrozenRETFoundEncoder(checkpoint)
    report['encoder_instances'] = 1
    report['loading_seconds'] = time.perf_counter() - start
    after = checkpoint.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Checkpoint changed during verification')
    loading = encoder.loading_report
    assert loading.required_tensors == loading.loaded_tensors == 294
    assert loading.required_parameters == loading.loaded_parameters == 303301632
    assert not loading.missing_keys and not loading.unexpected_keys
    report['loading'] = {
        'required_tensors': loading.required_tensors, 'loaded_tensors': loading.loaded_tensors,
        'required_parameters': loading.required_parameters, 'loaded_parameters': loading.loaded_parameters,
        'missing_keys': len(loading.missing_keys), 'unexpected_keys': len(loading.unexpected_keys),
        'allowed_unused_tensors': len(loading.unused_keys),
    }
    handles = [block.register_forward_pre_hook(monitor.check) for block in encoder.backbone.blocks]
    calls = [0]
    def count_call(module, args):
        calls[0] += 1
        monitor.check()
    handles.append(encoder.backbone.patch_embed.register_forward_pre_hook(count_call))
    try:
        # Analytic RGB ramps/checkerboard: no file decoding and no patient content.
        rows, cols = np.indices((224, 224))
        rgb = np.stack((cols % 256, rows % 256, ((rows // 16 + cols // 16) % 2) * 255), axis=-1).astype(np.uint8)
        x = preprocess_retfound(rgb, color_order='RGB').unsqueeze(0)
        identity = [(id(p), p.data_ptr(), p._version) for p in encoder.parameters()]
        times = {}
        def timed(name, fn):
            monitor.check()
            start = time.perf_counter()
            with torch.no_grad(): result = fn()
            times[name] = time.perf_counter() - start
            monitor.check()
            return result
        global_before = timed('global_before', lambda: encoder(x))
        adapter = FrozenRETFoundSpatialAdapter(encoder)
        assert adapter.encoder is encoder
        assert {id(p) for p in adapter.parameters()} == {id(p) for p in encoder.parameters()}
        normalized = []
        handle = encoder.backbone.norm.register_forward_hook(lambda m,a,y: normalized.append(y.detach()))
        try:
            reference = timed('direct_normalized_sequence', lambda: encoder.backbone.forward_features(x))
        finally:
            handle.remove()
        assert len(normalized) == 1 and torch.equal(reference, normalized[0])
        tokens = timed('adapter_tokens', lambda: adapter.patch_tokens(x))
        grid = timed('adapter_grid', lambda: adapter(x))
        repeated = timed('adapter_repeat', lambda: adapter(x))
        # Independent indexing: do not use the adapter's reshape helper.
        expected_grid = torch.empty_like(grid)
        for r in range(14):
            for c in range(14): expected_grid[:, :, r, c] = reference[:, 1 + 14*r + c, :]
        torch.testing.assert_close(tokens, reference[:, 1:, :], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(grid, expected_grid, atol=1e-6, rtol=1e-5)
        assert torch.equal(grid, repeated)
        assert not torch.equal(tokens[:, 0, :], reference[:, 0, :])
        assert tuple(tokens.shape) == (1, 196, 1024) and tuple(grid.shape) == (1, 1024, 14, 14)
        for value in (tokens, grid, repeated):
            assert value.dtype == torch.float32 and torch.isfinite(value).all()
            assert not value.requires_grad and value.grad_fn is None
        decoder = RETFoundSegmentationDecoder()
        model = FrozenRETFoundSegmenter(adapter, decoder).eval()
        logits = timed('integrated_forward', lambda: model(x))
        assert tuple(logits.shape) == (1, 2, 224, 224)
        assert logits.dtype == torch.float32 and torch.isfinite(logits).all()
        global_after = timed('global_after', lambda: encoder(x))
        assert torch.equal(global_before, global_after)
        assert torch.equal(global_before, reference[:, 0, :])
        assert identity == [(id(p), p.data_ptr(), p._version) for p in encoder.parameters()]
        assert all(not p.requires_grad and p.grad is None for p in encoder.parameters())
        assert all(not m.training for m in adapter.modules())
        assert all(p.requires_grad and p.grad is None for p in decoder.parameters())
        report.update({
            'verification_passed': True, 'forward_seconds': times, 'backbone_forward_calls': calls[0],
            'shared_parameter_storage': True, 'backbone_parameter_versions_unchanged': True,
            'patch_shape': list(tokens.shape), 'grid_shape': list(grid.shape), 'logit_shape': list(logits.shape),
            'decoder_trainable_parameters': sum(p.numel() for p in decoder.parameters() if p.requires_grad),
            'patch_max_absolute_error': (tokens-reference[:,1:,:]).abs().max().item(),
            'grid_max_absolute_error': (grid-expected_grid).abs().max().item(),
            'global_max_absolute_error': (global_after-global_before).abs().max().item(),
            'repeat_bitwise_equal': True, 'finite_float32': True, 'cls_removed_and_order_verified': True,
            'frozen_eval_detached_verified': True, 'normalization_hook_matches_reference': True,
            'spatial_map_bytes': grid.numel()*grid.element_size(),
            'decoder_parameter_bytes': sum(p.numel()*p.element_size() for p in decoder.parameters()),
        })
    finally:
        for handle in handles: handle.remove()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output', type=Path, default=Path('results/metrics/retfound_segmentation_checkpoint.json'))
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Evidence already exists; choose a new --output file')
    torch.set_num_threads(4)
    torch.manual_seed(20261204)
    start = time.perf_counter()
    monitor = ResourceMonitor()
    report = {
        'experiment_id': 'retfound_segmentation_synthetic_checkpoint_20261204',
        'base_commit': subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'device': 'cpu', 'precision': 'float32', 'batch_size': 1, 'threads': 4, 'seed': 20261204,
        'input': 'generated uint8 RGB x/y ramps and 16-pixel checkerboard; approved preprocessing',
        'medical_images_accessed': 0, 'optimizer_updates': 0, 'actual_checkpoint_backward_calls': 0,
        'atol': 1e-6, 'rtol': 1e-5, 'start_available_ram_bytes': monitor.minimum_available,
        'minimum_start_ram_bytes': MIN_START_RAM, 'running_ram_guard_bytes': MIN_RUNNING_RAM,
        'memory_sampling_seconds': .1, 'dependencies': {
            name: importlib.metadata.version(name) for name in ('torch','torchvision','timm','numpy','Pillow','psutil')},
        'source_sha256': {p: hashlib.sha256((ROOT/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in (
            'src/models/retfound.py','src/models/retfound_spatial.py','src/models/retfound_segmentation.py',
            'src/data/retfound_preprocess.py','scripts/verify_retfound_segmentation.py')},
    }
    monitor.thread.start()
    try:
        verify(args.checkpoint, report, monitor)
    except (MemoryError, OSError, ValueError, AssertionError, RuntimeError) as exc:
        # Class only: do not export absolute paths in exception text.
        report.update(verification_passed=False, failure_type=type(exc).__name__)
    finally:
        monitor.done.set(); monitor.thread.join(); monitor.sample()
    report.update(total_seconds=time.perf_counter()-start,
                  minimum_available_ram_bytes=monitor.minimum_available,
                  peak_sampled_rss_bytes=monitor.peak_rss,
                  os_peak_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None),
                  resource_guard_triggered=monitor.low_memory.is_set())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2); handle.write('\n')
    print(json.dumps(report, indent=2))
    return 0 if report.get('verification_passed') else 1


if __name__ == '__main__':
    raise SystemExit(main())
