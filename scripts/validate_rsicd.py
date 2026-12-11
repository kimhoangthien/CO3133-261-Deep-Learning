"""Audit the downloaded Kaggle archive without assuming scene labels."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tokenize
import zipfile

from PIL import Image


def captions(value):
    """Read the mirror's NumPy-style array of quoted strings, without evaluation."""
    if not value.strip().startswith('[') or not value.strip().endswith(']'):
        raise ValueError('Expected a bracketed caption array')
    found = []
    for token in tokenize.generate_tokens(io.StringIO(value).readline):
        if token.type == tokenize.STRING:
            item = ast.literal_eval(token.string)
            if not isinstance(item, str):
                raise ValueError('Caption is not a string')
            found.append(item)
        elif token.type not in (tokenize.OP, tokenize.NL, tokenize.NEWLINE,
                                tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER):
            raise ValueError(f'Unexpected caption token: {token.string!r}')
        elif token.type == tokenize.OP and token.string not in ('[', ']', ','):
            raise ValueError(f'Unexpected caption punctuation: {token.string!r}')
    return found


# TODO(A3, Kim): Measure caption-label overlap after authoritative labels are available.
def audit(archive):
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        counts = Counter(names)
        splits = ('train', 'valid', 'test')
        rows, errors, hashes = [], [], defaultdict(set)
        for split in splits:
            with z.open(f'{split}.csv') as raw:
                reader = csv.DictReader(io.TextIOWrapper(raw, encoding='utf-8-sig', newline=''))
                fields = reader.fieldnames
                if fields != ['captions', 'filepath']:
                    raise ValueError(f'Unexpected columns in {split}.csv: {fields}')
                for line, row in enumerate(reader, 2):
                    path = row['filepath']
                    try:
                        texts = captions(row['captions'])
                    except (ValueError, SyntaxError, tokenize.TokenError) as exc:
                        errors.append(f'{split}.csv:{line}: {exc}')
                        texts = []
                    rows.append((split, path, texts))
        paths = Counter(path for _, path, _ in rows)
        ids = defaultdict(set)
        caption_splits = defaultdict(set)
        corrupt = []
        for split, path, texts in rows:
            ids[PurePosixPath(path).name].add(split)
            for text in texts:
                caption_splits[text].add(split)
            if counts[path] != 1:
                continue
            data = z.read(path)
            hashes[hashlib.sha256(data).hexdigest()].add(split)
            try:
                with Image.open(io.BytesIO(data)) as im:
                    im.verify()
            except (OSError, ValueError) as exc:
                corrupt.append([path, str(exc)])
        all_text = [c for _, _, cs in rows for c in cs]
        lengths = [len(c.split()) for c in all_text]
        images = [n for n in names if PurePosixPath(n).suffix.lower() in ('.jpg', '.jpeg', '.png')]
        return {
            'archive': str(archive), 'archive_entries': len(names),
            'root_files': [n for n in names if '/' not in n],
            'images_found': len(images), 'image_formats': dict(Counter(PurePosixPath(n).suffix.lower() for n in images)),
            'metadata_rows': len(rows), 'split_rows': dict(Counter(s for s, _, _ in rows)),
            'captions': len(all_text), 'captions_per_image': dict(sorted(Counter(len(c) for _, _, c in rows).items())),
            'empty_captions': sum(not c.strip() for c in all_text),
            'short_captions_under_3_words': sum(x < 3 for x in lengths),
            'long_captions_over_50_words': sum(x > 50 for x in lengths),
            'caption_length_words_min': min(lengths, default=None), 'caption_length_words_max': max(lengths, default=None),
            'duplicate_caption_records': len(all_text) - len(set(all_text)),
            'caption_texts_across_splits': sum(len(s) > 1 for s in caption_splits.values()),
            'missing_images': [p for _, p, _ in rows if not counts[p]],
            'missing_captions': [p for _, p, c in rows if not c],
            'orphan_images': sorted(set(images) - set(paths)),
            'duplicate_paths': {p: n for p, n in paths.items() if n > 1},
            'image_names_across_splits': sum(len(s) > 1 for s in ids.values()),
            'exact_image_hashes_across_splits': sum(len(s) > 1 for s in hashes.values()),
            'corrupt_images': corrupt, 'caption_parse_errors': errors,
            'labels': 'not present in CSV schema; class mapping not verified',
            'A2_DATA_FOUNDATION': 'BLOCKED', 'A3_DATA_FOUNDATION': 'BLOCKED',
            'status_reason': 'Reliable scene-class labels and a verified RSICD mapping are not established; classification requires both.',
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('data/rsicd/source.zip'))
    parser.add_argument('--output', type=Path, default=Path('data/rsicd/processed/validation_summary.json'))
    args = parser.parse_args()
    result = audit(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print('A2 DATA FOUNDATION: BLOCKED\nA3 DATA FOUNDATION: BLOCKED')


if __name__ == '__main__':
    main()
