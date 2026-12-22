import json
import os
from typing import Optional, Tuple


def read_train_state(train_state_file: str) -> Tuple[Optional[int], Optional[int]]:
    """Read the step and the epoch that a saved state recorded.

    train_state.json is written next to the model states. It holds the step the next run
    continues from and the epoch the training had reached. A state written by an older
    version may miss the epoch. A missing file means the state records nothing.
    """
    if not os.path.exists(train_state_file):
        return None, None
    with open(train_state_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("current_step"), data.get("current_epoch")


def calc_resume_start(
    initial_step: int,
    skip_until_initial_step: bool,
    resume_from_state: bool,
    epoch_from_state: Optional[int],
    steps_per_epoch: int,
    gradient_accumulation_steps: int,
) -> Tuple[int, int, int]:
    """Calculate where a resumed training starts.

    initial_step is the step count the training continues from, either from a CLI argument
    or from train_state.json. resume_from_state tells that initial_step came from the state,
    whose current_epoch also names the epoch to continue from.

    Returns (epoch_to_start, initial_step, global_step_offset):

    - epoch_to_start is the index of the first epoch the loop trains.
    - initial_step is the number of batches the first epoch skips. With
      skip_until_initial_step the batches are loaded and discarded, so the data after the
      skip is the same as without a resume; the count is in batches.
    - global_step_offset is the number of steps done before the resume. Without a skip the
      batches are not discarded, so the steps done before the resume stay in the offset and
      the step counter keeps counting from there; the progress bar, the step-based saving
      and stopping, and the next train_state.json then agree with the state.

    Without skip_until_initial_step, an initial_step from the CLI keeps the old behavior:
    only the epoch number is skipped for information, and no step is counted as done,
    because no optimizer or scheduler state is loaded for it.
    """
    if initial_step <= 0:
        return 0, initial_step, 0
    if skip_until_initial_step:
        skip_batches = initial_step * gradient_accumulation_steps
        epoch_to_start = skip_batches // steps_per_epoch
        return epoch_to_start, skip_batches, 0
    if resume_from_state and epoch_from_state is not None:
        return epoch_from_state, 0, initial_step
    return initial_step // steps_per_epoch, 0, 0
