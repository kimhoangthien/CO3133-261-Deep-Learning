"""Shared image-level manifest loading for the A2 and A3 data contracts."""
import csv
import json
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


# TODO(A2, Kim): Verify authoritative labels, split provenance and extracted image integrity.
# TODO(A3, Kim): Integrate stable caption IDs and tokenized batches with the multimodal trainer.
class RSICDBase(Dataset):
    """One row per image; labels must come from a verified external mapping."""
    def __init__(self, manifest, image_root, split, transform=None):
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'Unknown split: {split}')
        self.image_root = Path(image_root).resolve()
        self.transform = transform
        with open(manifest, encoding='utf-8-sig', newline='') as source:
            reader = csv.DictReader(source)
            required = {'image_id', 'image_path', 'label', 'captions', 'split'}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError('Manifest is missing required fields')
            all_rows = list(reader)
        ids = [row['image_id'] for row in all_rows]
        if any(not i for i in ids) or len(ids) != len(set(ids)):
            raise ValueError('Manifest image IDs must be nonempty and unique')
        if any(row['split'] not in ('train', 'val', 'test') for row in all_rows):
            raise ValueError('Manifest contains invalid split')
        if not all_rows or any(not row['label'].strip() for row in all_rows):
            raise ValueError('Classification blocked: verified labels are missing')
        self.classes = sorted({row['label'] for row in all_rows})
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}
        self.rows = [row for row in all_rows if row['split'] == split]
        for row in self.rows:
            path = (self.image_root / row['image_path']).resolve()
            if not path.is_relative_to(self.image_root):
                raise ValueError('Image path escapes image root')
            text = json.loads(row['captions'])
            if not isinstance(text, list) or not text or any(not isinstance(x, str) or not x.strip() for x in text):
                raise ValueError(f"Invalid captions for {row['image_id']}")
            row['_captions'] = text
            row['_path'] = path

    def __len__(self):
        return len(self.rows)

    def sample(self, index):
        row = self.rows[index]
        with Image.open(row['_path']) as image:
            image = image.convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, self.class_to_idx[row['label']], row


class RSICDImageDataset(RSICDBase):
    def __getitem__(self, index):
        image, label, _ = self.sample(index)
        return image, label


class RSICDMultimodalDataset(RSICDBase):
    """Always use the first source caption, for reproducible train and evaluation."""
    def __getitem__(self, index):
        image, label, row = self.sample(index)
        return {'image': image, 'text': row['_captions'][0], 'label': label,
                'image_id': row['image_id']}


def build_rsicd(config):
    """Build image classification loaders; multimodal tokenization is a future adapter."""
    import hashlib
    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms
    from src.core.seed import seed_worker

    if config['task'] != 'classification':
        raise ValueError('RSICD multimodal tokenization adapter is not integrated yet')
    options = config['dataset']
    root = Path(options.get('root', 'data/rsicd'))
    manifest = root / 'processed' / 'manifest.csv'
    image_root = root / 'raw'
    size = options.get('image_size', 224)
    transform = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    datasets = {split: RSICDImageDataset(manifest, image_root, split, transform)
                for split in ('train', 'val', 'test')}
    seed = config.get('seed', 42)
    loaders = {name: DataLoader(dataset, batch_size=options.get('batch_size', 32),
                                num_workers=options.get('num_workers', 0),
                                shuffle=name == 'train', worker_init_fn=seed_worker,
                                generator=torch.Generator().manual_seed(seed))
               for name, dataset in datasets.items()}
    classes = datasets['train'].classes
    metadata = {'name': 'rsicd', 'task': 'classification', 'num_classes': len(classes),
                'class_names': classes, 'input_shape': [3, size, size],
                'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
                'sizes': {name: len(dataset) for name, dataset in datasets.items()},
                'transform': repr(transform)}
    return {'loaders': loaders, 'metadata': metadata}
