from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from library.config_util import (
    DatasetBlueprint,
    DatasetGroupBlueprint,
    DreamBoothDatasetParams,
    DreamBoothSubsetParams,
    SubsetBlueprint,
    generate_dataset_group_by_blueprint,
)


def make_blueprint(tmp_path):
    caption = "a bird, on a branch"
    for i in range(4):
        Image.new("RGB", (64, 64)).save(tmp_path / f"{i}.png")
        (tmp_path / f"{i}.caption").write_text(caption, encoding="utf-8")

    params = DreamBoothSubsetParams(image_dir=str(tmp_path), caption_dropout_rate=1.0)
    blueprint = DatasetBlueprint(
        is_dreambooth=True,
        is_controlnet=False,
        params=DreamBoothDatasetParams(resolution=(64, 64), validation_split=0.5, validation_seed=42),
        subsets=[SubsetBlueprint(params)],
    )
    return DatasetGroupBlueprint([blueprint])


def test_validation_split_keeps_captions(tmp_path):
    train, val = generate_dataset_group_by_blueprint(make_blueprint(tmp_path))

    for dataset, expected, rate in ((train.datasets[0], "", 1.0), (val.datasets[0], "a bird, on a branch", 0.0)):
        assert len(dataset.image_data) == 2
        subset = dataset.subsets[0]
        assert subset.caption_dropout_rate == rate
        for image in dataset.image_data.values():
            assert dataset.process_caption(subset, image.caption) == expected


@pytest.mark.parametrize("model", ["anima", "moss"])
def test_validation_cache_reused_for_training(tmp_path, monkeypatch, model):
    from library.strategy_base import TextEncoderOutputsCachingStrategy, TextEncodingStrategy, TokenizeStrategy

    if model == "anima":
        from library.strategy_anima import AnimaTextEncoderOutputsCachingStrategy as Cache
    else:
        from library.strategy_moss_image import MossImageTextEncoderOutputsCachingStrategy as Cache

    def encode_tokens(tokenizer, models, captions):
        count = len(captions) if isinstance(captions, list) else 1
        embeds = torch.ones(count, 2, 3)
        mask = torch.ones(count, 2, dtype=torch.long)
        return (embeds, mask, mask, mask) if model == "anima" else (embeds, mask)

    cache = Cache(cache_to_disk=True, batch_size=2, skip_disk_cache_validity_check=False)
    monkeypatch.setattr(TokenizeStrategy, "_strategy", SimpleNamespace(tokenize=lambda captions: captions))
    monkeypatch.setattr(TextEncodingStrategy, "_strategy", SimpleNamespace(encode_tokens=encode_tokens))
    monkeypatch.setattr(TextEncoderOutputsCachingStrategy, "_strategy", cache)
    accelerator = SimpleNamespace(num_processes=1, process_index=0)
    blueprint = make_blueprint(tmp_path)
    train, val = generate_dataset_group_by_blueprint(blueprint)
    for dataset in (train.datasets[0], val.datasets[0]):
        dataset.new_cache_text_encoder_outputs([], accelerator)

    # Removing the split puts every former validation image back into training.
    blueprint.datasets[0].params.validation_split = 0.0
    train, _ = generate_dataset_group_by_blueprint(blueprint)
    monkeypatch.setattr(TokenizeStrategy.get_strategy(), "tokenize", lambda captions: pytest.fail("expected a cache hit"))
    train.datasets[0].new_cache_text_encoder_outputs([], accelerator)
    for key in val.image_data:
        outputs = cache.load_outputs_npz(train.image_data[key].text_encoder_outputs_npz)
        assert outputs[-1].item() == 1.0


@pytest.mark.parametrize("model", ["anima", "moss"])
def test_cached_validation_batch_can_be_reused(model, monkeypatch):
    from train_network import NetworkTrainer

    prompt = torch.ones(1, 3, 2)
    mask = torch.ones(1, 3, dtype=torch.long)
    if model == "anima":
        from anima_train_network import AnimaNetworkTrainer
        from library.strategy_anima import AnimaTextEncodingStrategy

        trainer, strategy = AnimaNetworkTrainer(), AnimaTextEncodingStrategy()
        cached = [prompt.clone(), mask.clone(), mask.clone(), mask.clone()]
    else:
        from moss_image_train_network import MossImageNetworkTrainer
        from library.strategy_moss_image import MossImageTextEncodingStrategy

        trainer, strategy = MossImageNetworkTrainer(), MossImageTextEncodingStrategy()
        cached = [prompt.clone(), mask.clone(), torch.zeros_like(prompt), torch.zeros_like(mask)]

    # An existing disk cache can carry a training dropout rate.
    cached.append(torch.ones(1))
    batch = {"text_encoder_outputs_list": cached}
    monkeypatch.setattr(NetworkTrainer, "process_batch", lambda self, batch, *args, **kwargs: batch["text_encoder_outputs_list"])
    for _ in range(2):
        outputs = trainer.process_batch(
            batch,
            text_encoders=None,
            unet=None,
            network=None,
            vae=None,
            noise_scheduler=None,
            vae_dtype=None,
            weight_dtype=None,
            accelerator=None,
            args=None,
            text_encoding_strategy=strategy,
            tokenize_strategy=None,
            is_train=False,
        )
        torch.testing.assert_close(outputs[0], prompt)
        torch.testing.assert_close(outputs[1], mask)
        assert batch["text_encoder_outputs_list"] is cached
