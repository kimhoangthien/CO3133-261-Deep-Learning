"""Download the public Kaggle mirror to a new local archive.

The public endpoint may require a Kaggle login if access policy changes. Never
put credentials in this script; authenticate through Kaggle's supported tools.
"""
import argparse
from pathlib import Path
import urllib.error
import urllib.request

URL = 'https://www.kaggle.com/api/v1/datasets/download/tomtillo/satellite-image-caption-generation'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/rsicd/source.zip'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise SystemExit(f'{args.output} already exists; refusing to overwrite it')
    partial = args.output.with_suffix(args.output.suffix + '.partial')
    if partial.exists():
        raise SystemExit(f'{partial} exists; inspect or remove the incomplete download first')
    try:
        with urllib.request.urlopen(URL, timeout=60) as response, partial.open('xb') as output:
            if 'zip' not in response.headers.get('Content-Type', '').lower():
                raise ValueError('Kaggle did not return a ZIP archive; check access/authentication')
            import shutil
            shutil.copyfileobj(response, output)
        partial.rename(args.output)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f'Kaggle download failed ({exc.code}). Check dataset access and Kaggle authentication; see https://www.kaggle.com/docs/api') from exc
    print(f'Downloaded {args.output}; inspect the archive before preparing data.')


if __name__ == '__main__':
    main()

