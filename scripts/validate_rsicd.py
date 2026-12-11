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
        hash_counts = Counter()
        hash_paths = defaultdict(list)
        for split, path, texts in rows:
            ids[PurePosixPath(path).name].add(split)
            for text in texts:
                caption_splits[text].add(split)
            if counts[path] != 1:
                continue
            data = z.read(path)
            digest = hashlib.sha256(data).hexdigest()
            hashes[digest].add(split)
            hash_counts[digest] += 1
            hash_paths[digest].append(path)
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
            'duplicate_exact_image_hashes': sum(n > 1 for n in hash_counts.values()),
            'duplicate_exact_image_records': sum(n - 1 for n in hash_counts.values() if n > 1),
            'duplicate_exact_image_paths': [paths for paths in hash_paths.values() if len(paths) > 1],
            'corrupt_images': corrupt, 'caption_parse_errors': errors,
            'labels': 'not present in CSV schema; class mapping not verified',
            'A2_DATA_FOUNDATION': 'BLOCKED', 'A3_DATA_FOUNDATION': 'BLOCKED',
            'status_reason': 'Reliable scene-class labels and a verified RSICD mapping are not established; classification requires both.',
        }


def validate_prepared(report, archive, manifest, image_root, class_dir, original_metadata, split_path):
    """Cross-check generated metadata and extracted images against their sources."""
    from prepare_rsicd import (read_labels, read_original_metadata, mapping_digest,
                               SOURCE_CLASS_MAP_SHA256, SOURCE_METADATA_SHA256, MIRROR_ARCHIVE_SHA256)
    labels = read_labels(class_dir)
    original = read_original_metadata(original_metadata)
    class_checksum = mapping_digest(labels)
    metadata_checksum = hashlib.sha256(original_metadata.read_bytes()).hexdigest()
    mirror_checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    source_checksums_match = (class_checksum == SOURCE_CLASS_MAP_SHA256 and
                              metadata_checksum == SOURCE_METADATA_SHA256 and
                              mirror_checksum == MIRROR_ARCHIVE_SHA256)
    with manifest.open(encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    ids = [row['image_id'] for row in rows]
    expected_splits = json.loads(split_path.read_text(encoding='utf-8-sig'))
    missing_raw, changed_raw, missing_labels, invalid_rows = [], [], [], []
    split_ids = defaultdict(set)
    same_original_captions = 0
    same_mirror_captions = 0
    manifest_captions = []
    manifest_caption_splits = defaultdict(set)
    mirror_rows = {}
    with zipfile.ZipFile(archive) as z:
        archive_names = set(z.namelist())
        for source_split in ('train', 'valid', 'test'):
            with z.open(source_split + '.csv') as source:
                for entry in csv.DictReader(io.TextIOWrapper(source, encoding='utf-8-sig', newline='')):
                    mirror_rows[entry['filepath']] = captions(entry['captions'])
        for row in rows:
            name, path, split = row['image_id'], row['image_path'], row['split']
            rel = PurePosixPath(path)
            if (rel.is_absolute() or '..' in rel.parts or rel.name != name
                    or split not in ('train', 'val', 'test') or path not in archive_names):
                invalid_rows.append(name)
                continue
            split_ids[split].add(name)
            if not row['label'] or labels.get(name) != row['label']:
                missing_labels.append(name)
            if name not in original or original[name]['split'] != split:
                invalid_rows.append(name)
            try:
                texts = json.loads(row['captions'])
                if not isinstance(texts, list) or not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
                    invalid_rows.append(name)
                    continue
                manifest_captions.extend(texts)
                for text in texts:
                    manifest_caption_splits[text].add(split)
                if texts == mirror_rows.get(path):
                    same_mirror_captions += 1
                if name in original and texts == [entry['raw'] for entry in original[name]['sentences']]:
                    same_original_captions += 1
                else:
                    invalid_rows.append(name)
            except (ValueError, TypeError, KeyError):
                invalid_rows.append(name)
            file = image_root.joinpath(*rel.parts)
            if not file.is_file():
                missing_raw.append(path)
            elif hashlib.sha256(file.read_bytes()).digest() != hashlib.sha256(z.read(path)).digest():
                changed_raw.append(path)
    split_matches = all(sorted(split_ids[name]) == sorted(expected_splits.get(name, []))
                        and len(expected_splits.get(name, [])) == len(split_ids[name])
                        for name in ('train', 'val', 'test'))
    ids_match = (len(ids) == len(set(ids)) and set(ids) == set(labels) == set(original))
    class_counts = Counter(row['label'] for row in rows if row['label'])
    split_class_counts = {name: dict(sorted(Counter(row['label'] for row in rows
                           if row['split'] == name and row['label']).items()))
                          for name in ('train', 'val', 'test')}
    report.update(manifest_rows=len(rows), unique_image_ids=len(set(ids)),
                  verified_class_count=len(class_counts), class_counts=dict(sorted(class_counts.items())),
                  split_class_counts=split_class_counts, missing_or_mismatched_labels=missing_labels,
                  missing_extracted_images=missing_raw, extracted_hash_mismatches=changed_raw,
                  invalid_manifest_rows=invalid_rows, source_ids_match=ids_match,
                  split_file_matches=split_matches, source_checksums_match=source_checksums_match,
                  source_class_mapping_sha256=class_checksum, original_metadata_sha256=metadata_checksum,
                  mirror_archive_sha256=mirror_checksum,
                  captions_exactly_matching_original_metadata=same_original_captions,
                  captions_differing_from_original_metadata=len(rows) - same_original_captions,
                  captions_exactly_matching_mirror_metadata=same_mirror_captions,
                  captions_differing_from_mirror_metadata=len(rows) - same_mirror_captions,
                  manifest_caption_count=len(manifest_captions),
                  manifest_duplicate_caption_records=len(manifest_captions) - len(set(manifest_captions)),
                  manifest_caption_texts_across_splits=sum(len(splits) > 1 for splits in manifest_caption_splits.values()))
    blockers = (not source_checksums_match or not ids_match or not split_matches or bool(missing_labels or missing_raw or changed_raw or invalid_rows)
                or any(report[k] for k in ('missing_images', 'missing_captions', 'empty_captions', 'orphan_images',
                                          'duplicate_paths', 'corrupt_images', 'caption_parse_errors',
                                          'image_names_across_splits', 'exact_image_hashes_across_splits')))
    # Structural validity does not establish semantic caption quality or usage rights.
    report['mirror_labels'] = report['labels']
    report['labels'] = 'mapped from pinned original per-class filename lists'
    report['A2_DATA_FOUNDATION'] = 'BLOCKED' if blockers else 'PASS'
    # Original image bytes have not been compared against the source release;
    # the independently required semantic pair-quality review is also pending.
    report['A3_DATA_FOUNDATION'] = 'BLOCKED'
    report['a3_status_reason'] = 'Original image byte equivalence and semantic pair-quality review remain unverified.'
    report['status_reason'] = ('Integrity or source matching failed.' if blockers else
                               'Structural checks passed; original-versus-mirror image byte equivalence, semantic alignment, license and approval require review.')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('data/rsicd/source.zip'))
    parser.add_argument('--output', type=Path, default=Path('data/rsicd/processed/validation_summary.json'))
    parser.add_argument('--manifest', type=Path, default=Path('data/rsicd/processed/manifest.csv'))
    parser.add_argument('--image-root', type=Path, default=Path('data/rsicd/raw'))
    parser.add_argument('--class-dir', type=Path, default=Path('data/rsicd/source_metadata/txtclasses_rsicd'))
    parser.add_argument('--original-metadata', type=Path, default=Path('data/rsicd/source_metadata/dataset_rsicd.json'))
    parser.add_argument('--split', type=Path, default=Path('data/rsicd/splits/hosted_split.json'))
    args = parser.parse_args()
    result = audit(args.archive)
    result = validate_prepared(result, args.archive, args.manifest, args.image_root,
                               args.class_dir, args.original_metadata, args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"A2 DATA FOUNDATION: {result['A2_DATA_FOUNDATION']}\nA3 DATA FOUNDATION: {result['A3_DATA_FOUNDATION']}")


if __name__ == '__main__':
    main()
