"""The epoch-increment line is logged once per epoch, also with DataLoader workers (issue #2526)."""

import logging
from functools import partial
from multiprocessing import Value

from torch.utils.data import DataLoader

from library.dataset import BaseDataset, collator_class

MESSAGE = "epoch is incremented. current_epoch: 0, epoch: 1"


class _BucketDataset(BaseDataset):
    """Only what set_current_epoch touches."""

    def __init__(self, num_items):
        super().__init__(resolution=(64, 64), network_multiplier=1.0, train_inpainting=False, debug_dataset=False)
        self.num_items = num_items
        self.shuffles = 0

    def shuffle_buckets(self):
        self.shuffles += 1

    def __len__(self):
        return self.num_items

    def __getitem__(self, index):
        return {"epoch": self.current_epoch, "shuffles": self.shuffles}


def _log_worker_to_file(worker_id, directory):
    logger = logging.getLogger("library.dataset")
    logger.addHandler(logging.FileHandler(f"{directory}/worker_{worker_id}.log", encoding="utf-8"))
    logger.setLevel(logging.INFO)


def test_logged_once_over_all_workers(tmp_path):
    num_workers = 2
    dataset = _BucketDataset(num_items=num_workers * 3)
    epoch, step = Value("i", 0), Value("i", 0)
    loader = DataLoader(
        dataset,
        batch_size=1,
        collate_fn=collator_class(epoch, step, None),
        num_workers=num_workers,
        persistent_workers=True,
        worker_init_fn=partial(_log_worker_to_file, directory=str(tmp_path)),
    )

    epoch.value = 1
    batches = list(loader)
    del loader

    lines = [line for path in sorted(tmp_path.glob("worker_*.log")) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines.count(MESSAGE) == 1, lines
    # Every worker still moved on to the new epoch and shuffled its buckets.
    assert [(b["epoch"], b["shuffles"]) for b in batches[num_workers:]] == [(1, 1)] * (len(batches) - num_workers)


def test_logged_in_the_main_process(caplog):
    dataset = _BucketDataset(num_items=2)
    epoch, step = Value("i", 0), Value("i", 0)
    loader = DataLoader(dataset, batch_size=1, collate_fn=collator_class(epoch, step, dataset), num_workers=0)

    epoch.value = 1
    with caplog.at_level(logging.INFO, logger="library.dataset"):
        list(loader)

    assert [record.getMessage() for record in caplog.records].count(MESSAGE) == 1, caplog.records
    assert (dataset.current_epoch, dataset.shuffles) == (1, 1)
