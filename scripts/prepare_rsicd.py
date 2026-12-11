"""Build a label-free shared manifest from the inspected Kaggle archive."""
import argparse
import csv
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

from validate_rsicd import audit, captions


# TODO(A2, Kim): Finalize the shared manifest and split only after source and labels are verified.
def prepare(archive, output, split_path):
    report = audit(archive)
    for key in ('missing_images', 'missing_captions', 'orphan_images', 'duplicate_paths',
                'corrupt_images', 'caption_parse_errors', 'image_names_across_splits',
                'exact_image_hashes_across_splits'):
        if report[key]:
            raise ValueError(f'Cannot prepare: audit found {key}')
    rows = []
    with zipfile.ZipFile(archive) as z:
        for source_split, split in [('train', 'train'), ('valid', 'val'), ('test', 'test')]:
            with z.open(source_split + '.csv') as raw:
                for row in csv.DictReader(io.TextIOWrapper(raw, encoding='utf-8-sig', newline='')):
                    path = PurePosixPath(row['filepath'])
                    if path.is_absolute() or '..' in path.parts or path.parts[0] != source_split:
                        raise ValueError(f'Unsafe or unexpected path: {path}')
                    rows.append({'image_id': path.name, 'image_path': str(path), 'label': '',
                                 'captions': json.dumps(captions(row['captions']), ensure_ascii=False),
                                 'split': split})
    rows.sort(key=lambda row: row['image_id'])
    if len({row['image_id'] for row in rows}) != len(rows):
        raise ValueError('Image IDs are not unique')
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
    p.add_argument('--manifest', type=Path, default=Path('data/rsicd/processed/manifest.csv'))
    p.add_argument('--split', type=Path, default=Path('data/rsicd/splits/hosted_split.json'))
    args = p.parse_args()
    print(f'Prepared {prepare(args.archive, args.manifest, args.split)} image rows; scene labels remain unverified.')


if __name__ == '__main__':
    main()
