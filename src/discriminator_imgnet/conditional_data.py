"""Read-only verified access to completed real/fake caches, including Kaggle ZIPs."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import threading
import zipfile

from .common import atomic_write, fingerprint, read_json, sha256
from .conditional_config import EXPECTED_FAKE_IDENTITY, EXPECTED_REAL_IDENTITY
from .fake_cache import FakeDataset, cache_identity, shard_plan, validate_cache
from .imagenet_input import walk_inputs
from .real_cache import load_real_bundle


@contextmanager
def progress(label):
    """Heartbeat for existing exhaustive validators, which intentionally do no logging."""
    done = threading.Event()
    def heartbeat():
        while not done.wait(30):
            print(f"{label}: still working...", flush=True)
    thread = threading.Thread(target=heartbeat, daemon=True)
    print(f"{label}...", flush=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def _safe_relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or '..' in path.parts or '\\' in name:
        raise ValueError(f"Unsafe snapshot path: {name}")
    return path


def _snapshot_metadata(meta):
    check = dict(meta)
    identity = check.pop('snapshot_id', None)
    if meta.get('format_version') != 2 or fingerprint(check) != identity:
        raise ValueError('Invalid snapshot identity')
    if not meta.get('files'):
        raise ValueError('Empty snapshot')
    for name in meta['files']:
        _safe_relative(name)
    return meta


def extract_bundle(archive, destination):
    """Restore only checksummed data entries. Accept a single enclosing ZIP folder.

    Never write to Kaggle Input. An interrupted extraction can be retried; every
    previously restored byte is verified. Source code from input ZIPs is ignored.
    """
    archive, destination = Path(archive), Path(destination).resolve()
    companion = Path(str(archive) + '.json')
    if companion.exists() and read_json(companion).get('sha256') != sha256(archive):
        raise ValueError('ZIP checksum mismatch')
    with progress(f'Checking/extracting {archive.name}'), zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(set(names)) != len(names):
            raise ValueError('Duplicate ZIP entries')
        for name in names:
            _safe_relative(name)
        manifests = [n for n in names if PurePosixPath(n).name == 'snapshot.json']
        if len(manifests) != 1:
            raise ValueError('Expected exactly one snapshot.json in dataset ZIP')
        snapshot = manifests[0]
        prefix = snapshot[:-len('snapshot.json')]
        meta = _snapshot_metadata(json.loads(z.read(snapshot)))
        expected = {prefix + 'data/' + n for n in meta['files']}
        actual = {n for n in names if n.startswith(prefix + 'data/') and not n.endswith('/')}
        if actual != expected:
            raise ValueError('ZIP data entries differ from snapshot manifest')
        for i, (name, digest) in enumerate(sorted(meta['files'].items())):
            target = (destination / name).resolve()
            if not target.is_relative_to(destination):
                raise ValueError('Snapshot target escapes destination')
            member = prefix + 'data/' + name
            # Verify uncompressed bytes even when a restored target already exists.
            hasher = hashlib.sha256()
            with z.open(member) as f:
                for block in iter(lambda: f.read(1024 * 1024), b''):
                    hasher.update(block)
            if hasher.hexdigest() != digest:
                raise ValueError(f'Snapshot checksum mismatch: {name}')
            if target.exists():
                if sha256(target) != digest:
                    raise ValueError(f'Restore conflict: {target}')
            else:
                def copy(dest, member=member):
                    with z.open(member) as f:
                        shutil.copyfileobj(f, dest)
                atomic_write(target, copy)
            if i % 100 == 0:
                print(f'  files {i + 1}/{len(expected)}', flush=True)
    return destination


def _is_bundle(path, kind):
    if kind == 'real':
        return (path / 'manifests/dataset_metadata.json').is_file() and (path / 'uint8_cache').is_dir()
    meta = path / 'metadata.json'
    if not meta.is_file() or not (path / 'validation').is_dir():
        return False
    return 'plan' in read_json(meta)


def resolve_bundle(explicit, kind, input_root, restore_root):
    if kind not in ('real', 'fake'):
        raise ValueError('Unknown bundle kind')
    search = Path(explicit) if explicit is not None else Path(input_root)
    if not search.exists():
        raise FileNotFoundError(search)
    if search.is_file():
        if search.suffix.lower() != '.zip':
            raise ValueError('Bundle file must be a ZIP snapshot')
        search = extract_bundle(search, Path(restore_root) / kind / sha256(search)[:16])
    candidates, archives = [], []
    for directory, files in walk_inputs(search):
        if _is_bundle(directory, kind):
            candidates.append(directory)
        for name in files:
            if (kind == 'real' and name in ('canonical_real_uint8_latest.zip', 'canonical_real_latest.zip')
                    or kind == 'fake' and name.startswith('fake_') and name.endswith('_latest.zip')):
                archives.append(directory / name)
    # Prefer directly mounted directories over their packed duplicate.
    if len(candidates) == 1:
        return candidates[0]
    if candidates or len(archives) > 1:
        raise ValueError(f'Multiple {kind} inputs; set {kind.upper()}_BUNDLE_ROOT / FAKE_CACHE_ROOT explicitly: {candidates + archives}')
    if archives:
        return resolve_bundle(archives[0], kind, input_root, restore_root)
    raise FileNotFoundError(f'No completed {kind} bundle under {search}; attach the saved dataset')


def load_datasets(real_root, fake_root, *, canonical=True,
                  expected_real_identity=EXPECTED_REAL_IDENTITY,
                  expected_fake_identity=EXPECTED_FAKE_IDENTITY):
    """No source access, resampling, resizing, model weights, or generation."""
    with progress('Verifying all real manifests and uint8 shard checksums'):
        bundle = load_real_bundle(real_root, canonical=canonical, expected_identity=expected_real_identity)
    header = read_json(Path(fake_root) / 'metadata.json')
    fake_identity = fingerprint(cache_identity(header))
    if expected_fake_identity and not fake_identity.startswith(expected_fake_identity):
        raise ValueError('Fake cache identity differs from the completed EM100 FP16 experiment')
    if any(type(r['class_id']) is not int or not 0 <= r['class_id'] < 1000 for r in header['plan']):
        raise ValueError('Invalid original fake class IDs')
    catalog = dict(shard_plan(header['plan'], header['shard_size']))
    sidecars = {p.relative_to(fake_root).as_posix()[:-5] for p in Path(fake_root).glob('*/*.npz.json')}
    # load_shard can repair a sidecar in generation mode. Here all sidecars must
    # already exist, keeping mounted input datasets strictly read-only.
    if set(catalog) != sidecars:
        raise ValueError('Fake cache missing/extra checksum sidecars; restore an intact bundle')
    for name, rows in catalog.items():
        if read_json(str(Path(fake_root) / name) + '.json').get('samples') != len(rows):
            raise ValueError('Fake sidecar sample count mismatch')
    with progress('Verifying fake shard checksums, pixel hashes, sample IDs and seeds'):
        report = validate_cache(fake_root, header)
        ft, fv = (FakeDataset(fake_root, split, header) for split in ('train', 'validation'))
    ids = {m['class_id'] for m in bundle.mapping}
    counts = {}
    for name, dataset, classes, per_class in (
        ('real_train', bundle.train, [r['class_id'] for r in bundle.train.rows], 100),
        ('real_validation', bundle.validation, [r['class_id'] for r in bundle.validation.rows], 10),
        ('fake_train', ft, ft.classes.tolist(), 16),
        ('fake_validation', fv, fv.classes.tolist(), 4)):
        count = Counter(classes)
        if set(count) != ids or (canonical and count != Counter({c: per_class for c in range(1000)})):
            raise ValueError(f'Class distribution mismatch: {name}')
        counts[name] = {str(c): n for c, n in sorted(count.items())}
    if set(report['split_counts']) != {'train', 'validation'} or set(ft.sample_ids) & set(fv.sample_ids):
        raise ValueError('Fake split leakage or unexpected split')
    provenance = {'real_identity': bundle.identity, 'fake_identity': fake_identity,
                  'real_metadata': bundle.metadata, 'class_mapping': bundle.mapping,
                  'fake_metadata': header, 'class_counts': counts,
                  'normalization': 'float32 / 127.5 - 1',
                  'fake_class_meaning': 'generator condition, not independently verified semantic class'}
    print('Verified dataset sizes:', len(bundle.train), len(bundle.validation), len(ft), len(fv), flush=True)
    return (bundle.train, ft, bundle.validation, fv), provenance
