"""Build the shared manifest from pinned original RSICD labels and captions."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

from validate_rsicd import audit


# TODO(A2, Kim): Finalize the shared manifest and split only after source and labels are verified.
def read_labels(class_dir):
    """Read the original RSICD per-class filename lists without inferring labels."""
    labels = {}
    files = sorted(class_dir.glob('*.txt'))
    if not files:
        raise ValueError(f'No source class lists found in {class_dir}')
    for file in files:
        for line in file.read_text(encoding='utf-8-sig').splitlines():
            image_id = line.strip()
            if not image_id:
                continue
            if PurePosixPath(image_id).name != image_id or image_id in labels:
                raise ValueError(f'Duplicate or invalid class-list identifier: {image_id}')
            labels[image_id] = file.stem
    return labels


def read_original_metadata(path):
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    images = data['images']
    records = {entry['filename']: entry for entry in images}
    if len(records) != len(images):
        raise ValueError('Original metadata contains duplicate filenames')
    return records


MIRROR_ARCHIVE_SHA256 = '09637cb25b3035cb44a863fbe13269c38d5afb1f2b471f1bf39ab38c308cec48'
SOURCE_CLASS_MAP_SHA256 = '18d2564f5a2f4c30eb651d024c9676a433fddcccb99c88533d98c11fa28e2e63'
SOURCE_METADATA_SHA256 = '5e342037d469d074711676bdb9c02b6942a624530b1959d24d2734e68af9cede'


def mapping_digest(labels):
    payload = json.dumps(labels, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def prepare(archive, output, split_path, class_dir=None, original_metadata=None,
            class_map_sha256=SOURCE_CLASS_MAP_SHA256, metadata_sha256=SOURCE_METADATA_SHA256,
            mirror_sha256=MIRROR_ARCHIVE_SHA256):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != mirror_sha256:
        raise ValueError('Mirror archive checksum does not match the audited source')
    report = audit(archive)
    for key in ('missing_images', 'missing_captions', 'orphan_images', 'duplicate_paths',
                'corrupt_images', 'caption_parse_errors', 'image_names_across_splits',
                'exact_image_hashes_across_splits'):
        if report[key]:
            raise ValueError(f'Cannot prepare: audit found {key}')
    if class_dir is None or original_metadata is None:
        raise ValueError('Original class lists and metadata are required; see assignment README')
    labels = read_labels(class_dir)
    original = read_original_metadata(original_metadata)
    if mapping_digest(labels) != class_map_sha256:
        raise ValueError('Class list mapping checksum does not match the expected source')
    if hashlib.sha256(original_metadata.read_bytes()).hexdigest() != metadata_sha256:
        raise ValueError('Original metadata checksum does not match the expected source')
    rows = []
    with zipfile.ZipFile(archive) as z:
        for source_split, split in [('train', 'train'), ('valid', 'val'), ('test', 'test')]:
            with z.open(source_split + '.csv') as raw:
                for row in csv.DictReader(io.TextIOWrapper(raw, encoding='utf-8-sig', newline='')):
                    path = PurePosixPath(row['filepath'])
                    if path.is_absolute() or '..' in path.parts or path.parts[0] != source_split:
                        raise ValueError(f'Unsafe or unexpected path: {path}')
                    rows.append({'image_id': path.name, 'image_path': str(path), 'label': labels.get(path.name, ''),
                                 'captions': json.dumps([item['raw'] for item in original[path.name]['sentences']], ensure_ascii=False),
                                 'split': split})
    rows.sort(key=lambda row: row['image_id'])
    if len({row['image_id'] for row in rows}) != len(rows):
        raise ValueError('Image IDs are not unique')
    ids = {row['image_id'] for row in rows}
    if ids != set(labels) or ids != set(original):
        raise ValueError('Original class lists, original metadata and mirror IDs do not match exactly')
    for row in rows:
        if original[row['image_id']]['split'] != row['split']:
            raise ValueError(f"Original and mirror split differ for {row['image_id']}")
    split = {name: [r['image_id'] for r in rows if r['split'] == name]
             for name in ('train', 'val', 'test')}
    output.parent.mkdir(parents=True, exist_ok=True)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=['image_id', 'image_path', 'label', 'captions', 'split'], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    split_path.write_text(json.dumps(split, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, default=Path('data/rsicd/source.zip'))
    p.add_argument('--class-dir', type=Path, default=Path('data/rsicd/source_metadata/txtclasses_rsicd'))
    p.add_argument('--original-metadata', type=Path, default=Path('data/rsicd/source_metadata/dataset_rsicd.json'))
    p.add_argument('--mirror-sha256', default=MIRROR_ARCHIVE_SHA256)
    p.add_argument('--class-map-sha256', default=SOURCE_CLASS_MAP_SHA256)
    p.add_argument('--metadata-sha256', default=SOURCE_METADATA_SHA256)
    p.add_argument('--manifest', type=Path, default=Path('data/rsicd/processed/manifest.csv'))
    p.add_argument('--split', type=Path, default=Path('data/rsicd/splits/hosted_split.json'))
    args = p.parse_args()
    print(f'Prepared {prepare(args.archive, args.manifest, args.split, args.class_dir, args.original_metadata, args.class_map_sha256, args.metadata_sha256, args.mirror_sha256)} image rows with source class labels.')


if __name__ == '__main__':
    main()
