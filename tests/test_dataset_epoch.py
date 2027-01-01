import random
from collections import Counter
from dataclasses import asdict
from types import SimpleNamespace

import torch
from PIL import Image
from torch.utils.data import DataLoader

import library.dataset as dataset_util
from library.config_util import DreamBoothDatasetParams, DreamBoothSubsetParams
from library.dreambooth_dataset import DreamBoothDataset
from library.subset import DreamBoothSubset


def test_first_batch_uses_current_epoch_without_workers(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_util, "random", random.Random())
    paths = [tmp_path / f"{i}.png" for i in range(5)]
    for path in paths:
        Image.new("RGB", (64, 64)).save(path)

    subset = DreamBoothSubsetParams(image_dir=str(tmp_path), class_tokens="cat", num_repeats=2, caption_dropout_every_n_epochs=2)
    params = DreamBoothDatasetParams(resolution=(64, 64), batch_size=3)
    dataset = DreamBoothDataset([DreamBoothSubset(**asdict(subset))], is_training_dataset=True, **asdict(params))
    dataset.tokenize_strategy = SimpleNamespace(tokenize=lambda caption: [])
    dataset.make_buckets()
    group = dataset_util.DatasetGroup([dataset])
    collator = dataset_util.collator_class(SimpleNamespace(value=0), SimpleNamespace(value=0), group)
    loader = DataLoader(group, num_workers=0, collate_fn=collator, generator=torch.Generator())

    # With 10 samples and a batch size of 3, one batch is partial.
    expected = Counter({str(path): 2 for path in paths})
    for number, caption in [(1, "cat"), (2, "")]:
        collator.set_epoch(number)
        batches = list(loader)
        assert Counter(key for batch in batches for key in batch["image_keys"]) == expected
        assert all(text == caption for batch in batches for text in batch["captions"])


def test_set_epoch_updates_shared_counter_with_workers():
    epoch = SimpleNamespace(value=0)
    collator = dataset_util.collator_class(epoch, SimpleNamespace(value=0), None)
    collator.set_epoch(3)
    assert epoch.value == 3
