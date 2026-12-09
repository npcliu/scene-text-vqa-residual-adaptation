"""Checkpoint primitives for this reproduction; no changes to the official trainer."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import uuid

import numpy as np
import torch


def capture_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch_cpu': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if state['torch_cuda']:
        torch.cuda.set_rng_state_all(state['torch_cuda'])


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(16 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_checkpoint(payload, destination):
    """Save only into the current run, then publish a checksum sidecar."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sidecar = destination.with_suffix(destination.suffix + '.json')
    if destination.exists() and sidecar.exists():
        # Publish a valid previous generation before replacing either current file.
        # It remains usable if a crash lands between checkpoint and sidecar rename.
        previous = destination.with_name(destination.stem+'.previous'+destination.suffix)
        previous_metadata = previous.with_suffix(previous.suffix+'.json')
        prior = json.loads(sidecar.read_text())
        if sha256_file(destination) != prior['sha256']:
            raise ValueError('Existing resume state is corrupt; preserve it for inspection')
        link = destination.parent / ('.resume-link-'+uuid.uuid4().hex)
        os.link(destination,link)
        os.replace(link,previous)
        with tempfile.NamedTemporaryFile(mode='w',dir=destination.parent,prefix='.resume-meta-',suffix='.tmp',delete=False) as stream:
            temporary=Path(stream.name)
            json.dump(prior,stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary,previous_metadata)
        descriptor=os.open(destination.parent,os.O_RDONLY)
        try:os.fsync(descriptor)
        finally:os.close(descriptor)
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.resume-', suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, destination)
    metadata = {'sha256': sha256_file(destination), 'size_bytes': destination.stat().st_size,
                'schema_version': 1, 'kind': 'local MAA reproduction resume state'}
    with tempfile.NamedTemporaryFile(mode='w',dir=destination.parent,prefix='.resume-meta-',suffix='.tmp',delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(metadata,stream,indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary,sidecar)
    descriptor=os.open(destination.parent,os.O_RDONLY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)
    return metadata


def load_trusted_checkpoint(path, run_directory):
    """Load only our known run checkpoint, never an arbitrary external pickle."""
    path, run_directory = Path(path).resolve(), Path(run_directory).resolve()
    if not path.is_relative_to(run_directory):
        raise ValueError('Resume checkpoint must belong to this trusted local run directory')
    metadata = json.loads(path.with_suffix(path.suffix+'.json').read_text())
    if metadata['kind'] != 'local MAA reproduction resume state':
        raise ValueError('Unknown checkpoint provenance')
    if path.stat().st_size != metadata['size_bytes'] or sha256_file(path) != metadata['sha256']:
        raise ValueError('Resume checkpoint checksum/length mismatch')
    # This explicit pickle load is limited to our own generated job state above.
    return torch.load(path, map_location='cpu', weights_only=False)


class FixedOrderBatchSampler:
    """Restore using completed batches, independently of DataLoader prefetching."""
    def __init__(self, order, batch_size, completed_batches=0):
        self.order = list(order)
        self.batch_size = batch_size
        self.completed_batches = completed_batches
        if batch_size < 1 or completed_batches < 0:
            raise ValueError('Invalid batch size or completed batch cursor')
        if completed_batches > (len(self.order)+batch_size-1)//batch_size:
            raise ValueError('Completed batch cursor exceeds the epoch')

    def __iter__(self):
        start = self.completed_batches * self.batch_size
        for offset in range(start, len(self.order), self.batch_size):
            yield self.order[offset:offset+self.batch_size]

    def __len__(self):
        total = (len(self.order)+self.batch_size-1)//self.batch_size
        return max(0,total-self.completed_batches)
