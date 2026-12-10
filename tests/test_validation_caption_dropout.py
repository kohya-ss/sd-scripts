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


def test_validation_split_keeps_captions(tmp_path):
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
    train, val = generate_dataset_group_by_blueprint(DatasetGroupBlueprint([blueprint]))

    for dataset, expected, rate in ((train.datasets[0], "", 1.0), (val.datasets[0], caption, 0.0)):
        assert len(dataset.image_data) == 2
        subset = dataset.subsets[0]
        for image in dataset.image_data.values():
            assert dataset.process_caption(subset, image.caption) == expected
            assert image.caption_dropout_rate == rate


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
