"""Audit exact class-name mentions without altering source captions."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def class_phrase(label):
    return re.sub(r"[_\W]+", " ", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", label)).strip().casefold()


def mentions(label, text):
    words = class_phrase(label).split()
    return bool(words and re.search(r"(?<!\w)" + r"[\W_]+".join(map(re.escape, words)) + r"(?!\w)", text.casefold()))


def analyze(manifest, output):
    with Path(manifest).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    stats = defaultdict(Counter)
    for row in rows:
        texts = json.loads(row["captions"])
        if not isinstance(texts, list) or not texts or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError(f"Invalid captions for {row['image_id']}")
        counts = stats[row["label"]]
        counts["images"] += 1
        counts["captions"] += len(texts)
        counts["caption_mentions"] += sum(mentions(row["label"], t) for t in texts)
        counts["first_caption_mentions"] += mentions(row["label"], texts[0])
    fields = ["class", "phrase", "images", "captions", "caption_mentions", "caption_mention_rate", "first_caption_mentions", "first_caption_mention_rate"]
    result = []
    for label, counts in sorted(stats.items()):
        result.append(dict(zip(fields, [label, class_phrase(label), counts["images"], counts["captions"], counts["caption_mentions"], counts["caption_mentions"] / counts["captions"], counts["first_caption_mentions"], counts["first_caption_mentions"] / counts["images"]])))
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/rsicd/processed/manifest.csv")
    parser.add_argument("--output", default="data/rsicd/processed/caption_label_overlap.csv")
    args = parser.parse_args()
    rows = analyze(args.manifest, args.output)
    print(f"Wrote {len(rows)} classes to {args.output}")
    print(f"Caption mentions: {sum(x['caption_mentions'] for x in rows)}/{sum(x['captions'] for x in rows)}")
    print(f"First-caption mentions: {sum(x['first_caption_mentions'] for x in rows)}/{sum(x['images'] for x in rows)}")


if __name__ == "__main__":
    main()
