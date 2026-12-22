import json
import os

import pytest

from library.train_state import calc_resume_start, read_train_state


@pytest.fixture
def state_dir(tmp_path):
    return tmp_path


def write_state(state_dir, data):
    path = os.path.join(state_dir, "train_state.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return path


class TestReadTrainState:
    def test_missing_file_reads_nothing(self, state_dir):
        path = os.path.join(state_dir, "train_state.json")
        assert read_train_state(path) == (None, None)

    def test_reads_step_and_epoch(self, state_dir):
        path = write_state(state_dir, {"current_epoch": 5, "current_step": 4350})
        assert read_train_state(path) == (4350, 5)

    def test_state_without_epoch_reads_step_only(self, state_dir):
        path = write_state(state_dir, {"current_step": 4350})
        assert read_train_state(path) == (4350, None)


class TestCalcResumeStart:
    STEPS_PER_EPOCH = 1450

    def test_resume_from_state_continues_epoch_and_step(self):
        epoch_to_start, initial_step, offset = calc_resume_start(
            initial_step=4350,
            skip_until_initial_step=False,
            resume_from_state=True,
            epoch_from_state=5,
            steps_per_epoch=self.STEPS_PER_EPOCH,
            gradient_accumulation_steps=1,
        )
        assert (epoch_to_start, initial_step, offset) == (5, 0, 4350)

    def test_resume_from_state_does_not_divide_steps_into_epochs(self):
        epoch_to_start, _, _ = calc_resume_start(
            initial_step=4350,
            skip_until_initial_step=False,
            resume_from_state=True,
            epoch_from_state=5,
            steps_per_epoch=870,
            gradient_accumulation_steps=1,
        )
        assert epoch_to_start == 5

    def test_state_without_epoch_keeps_the_epoch_from_step_count(self):
        epoch_to_start, initial_step, offset = calc_resume_start(
            initial_step=4350,
            skip_until_initial_step=False,
            resume_from_state=True,
            epoch_from_state=None,
            steps_per_epoch=self.STEPS_PER_EPOCH,
            gradient_accumulation_steps=1,
        )
        assert (epoch_to_start, initial_step, offset) == (3, 0, 0)

    def test_initial_step_from_cli_counts_no_done_steps(self):
        epoch_to_start, initial_step, offset = calc_resume_start(
            initial_step=4350,
            skip_until_initial_step=False,
            resume_from_state=False,
            epoch_from_state=None,
            steps_per_epoch=self.STEPS_PER_EPOCH,
            gradient_accumulation_steps=1,
        )
        assert (epoch_to_start, initial_step, offset) == (3, 0, 0)

    def test_skip_until_initial_step_discards_batches(self):
        epoch_to_start, skip_batches, offset = calc_resume_start(
            initial_step=4350,
            skip_until_initial_step=True,
            resume_from_state=True,
            epoch_from_state=5,
            steps_per_epoch=self.STEPS_PER_EPOCH,
            gradient_accumulation_steps=2,
        )
        assert (epoch_to_start, skip_batches, offset) == (4350 * 2 // self.STEPS_PER_EPOCH, 4350 * 2, 0)

    def test_no_resume_starts_at_zero(self):
        assert calc_resume_start(
            initial_step=0,
            skip_until_initial_step=False,
            resume_from_state=False,
            epoch_from_state=None,
            steps_per_epoch=self.STEPS_PER_EPOCH,
            gradient_accumulation_steps=1,
        ) == (0, 0, 0)
