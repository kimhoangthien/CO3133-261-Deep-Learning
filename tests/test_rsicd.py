"""Checks for the untrusted mirror caption serialization."""
import pytest
from scripts.validate_rsicd import captions


def test_numpy_style_captions_preserve_text():
    assert captions("['one caption' \"It's another.\"]") == ["one caption", "It's another."]


def test_malformed_caption_array_is_rejected():
    with pytest.raises((ValueError, SyntaxError)):
        captions("[__import__('os')]")


@pytest.fixture
def tiny_manifest(tmp_path):
    import csv, json
    from PIL import Image
    root = tmp_path / 'images'; root.mkdir()
    entries = []
    for i, split in enumerate(('train', 'val', 'test')):
        name = f'{i}.png'
        Image.new('RGB', (8, 8), color=(i, 0, 0)).save(root / name)
        entries.append({'image_id': name, 'image_path': name, 'label': 'forest' if i == 1 else 'airport',
                        'captions': json.dumps(['First caption.', 'Second caption.']), 'split': split})
    manifest = tmp_path / 'manifest.csv'
    with manifest.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=entries[0].keys()); writer.writeheader(); writer.writerows(entries)
    return manifest, root, entries


def test_shared_datasets_and_stable_labels(tiny_manifest):
    from torch.utils.data import DataLoader
    from torchvision.transforms import ToTensor
    from src.datasets.rsicd import RSICDImageDataset, RSICDMultimodalDataset
    manifest, root, _ = tiny_manifest
    train = RSICDImageDataset(manifest, root, 'train', ToTensor())
    val = RSICDImageDataset(manifest, root, 'val', ToTensor())
    assert train.class_to_idx == val.class_to_idx == {'airport': 0, 'forest': 1}
    image, label = next(iter(DataLoader(train, batch_size=1)))
    assert image.shape == (1, 3, 8, 8) and label.tolist() == [0]
    paired = RSICDMultimodalDataset(manifest, root, 'test', ToTensor())
    assert paired[0]['text'] == 'First caption.'
    assert paired[0]['image_id'] == '2.png'
    assert {r['image_id'] for r in train.rows}.isdisjoint(r['image_id'] for r in val.rows)


def test_classification_rejects_unverified_labels(tiny_manifest):
    import csv
    from src.datasets.rsicd import RSICDImageDataset
    manifest, root, rows = tiny_manifest
    rows[1]['label'] = ''
    with manifest.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    with pytest.raises(ValueError, match='verified labels are missing'):
        RSICDImageDataset(manifest, root, 'train')


def test_duplicate_image_id_rejected(tiny_manifest):
    import csv
    from src.datasets.rsicd import RSICDImageDataset
    manifest, root, rows = tiny_manifest
    rows[1]['image_id'] = rows[0]['image_id']
    with manifest.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    with pytest.raises(ValueError, match='unique'):
        RSICDImageDataset(manifest, root, 'train')


def test_preparation_is_deterministic(tmp_path):
    import csv, io, subprocess, sys, zipfile
    from pathlib import Path
    from PIL import Image
    archive = tmp_path / 'source.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        for index, split in enumerate(('train', 'valid', 'test')):
            path = f'{split}/{index}.png'
            buf = io.BytesIO()
            Image.new('RGB', (4, 4), color=(index * 100, 0, 0)).save(buf, format='PNG')
            z.writestr(path, buf.getvalue())
            text = io.StringIO(newline='')
            writer = csv.DictWriter(text, fieldnames=['captions', 'filepath']); writer.writeheader()
            writer.writerow({'captions': "['one caption' 'another caption']", 'filepath': path})
            z.writestr(split + '.csv', text.getvalue())
    import json
    class_dir = tmp_path / 'classes'; class_dir.mkdir()
    (class_dir / 'Scene.txt').write_text('0.png\n1.png\n2.png\n', encoding='utf-8')
    original = tmp_path / 'original.json'
    original.write_text(json.dumps({'images': [{'filename': f'{i}.png', 'split': split,
        'sentences': [{'raw': 'original caption'}, {'raw': 'another caption'}]}
        for i, split in enumerate(('train', 'val', 'test'))]}), encoding='utf-8')
    manifest, split = tmp_path / 'manifest.csv', tmp_path / 'split.json'
    script = Path(__file__).resolve().parents[1] / 'scripts/prepare_rsicd.py'
    import hashlib
    mapping = {f'{i}.png': 'Scene' for i in range(3)}
    map_sha = hashlib.sha256(json.dumps(mapping, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    metadata_sha = hashlib.sha256(original.read_bytes()).hexdigest()
    archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    command = [sys.executable, str(script), '--mirror-sha256', archive_sha, '--class-map-sha256', map_sha, '--metadata-sha256', metadata_sha, '--archive', str(archive), '--manifest', str(manifest), '--split', str(split), '--class-dir', str(class_dir), '--original-metadata', str(original)]
    subprocess.run(command, check=True, capture_output=True)
    first = (manifest.read_bytes(), split.read_bytes())
    with manifest.open(encoding='utf-8', newline='') as handle:
        prepared = list(csv.DictReader(handle))
    assert {row['label'] for row in prepared} == {'Scene'}
    assert json.loads(prepared[0]['captions'])[0] == 'original caption'
    subprocess.run(command, check=True, capture_output=True)
    assert first == (manifest.read_bytes(), split.read_bytes())
    (class_dir / 'Scene.txt').write_text('0.png\n1.png\n', encoding='utf-8')
    rejected = subprocess.run(command, capture_output=True, text=True)
    assert rejected.returncode != 0
    assert 'checksum' in rejected.stderr
    assert first == (manifest.read_bytes(), split.read_bytes())


def test_source_class_lists_reject_duplicate_ids(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from prepare_rsicd import read_labels
    (tmp_path / 'one.txt').write_text('same.jpg\n', encoding='utf-8')
    (tmp_path / 'two.txt').write_text('same.jpg\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Duplicate'):
        read_labels(tmp_path)


def test_archive_audit_detects_cross_split_identical_images(tmp_path):
    import csv, io, zipfile
    from PIL import Image
    from scripts.validate_rsicd import audit
    archive = tmp_path / 'source.zip'
    picture = io.BytesIO(); Image.new('RGB', (4, 4)).save(picture, format='PNG')
    with zipfile.ZipFile(archive, 'w') as z:
        for i, split in enumerate(('train', 'valid', 'test')):
            path = f'{split}/{i}.png'
            z.writestr(path, picture.getvalue())
            stream = io.StringIO(newline='')
            writer = csv.DictWriter(stream, fieldnames=['captions', 'filepath']); writer.writeheader()
            writer.writerow({'captions': "['caption text']", 'filepath': path})
            z.writestr(split + '.csv', stream.getvalue())
    result = audit(archive)
    assert result['exact_image_hashes_across_splits'] == 1
    assert result['duplicate_exact_image_records'] == 2
