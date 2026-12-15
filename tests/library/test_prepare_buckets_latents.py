import numpy as np
import pytest
import torch
from PIL import Image
from diffusers import AutoencoderKL

from finetune import prepare_buckets_latents as prepare
from library.strategy_sd import SdSdxlLatentsCachingStrategy


@pytest.mark.parametrize("workers", [None, 0])
@pytest.mark.parametrize("with_mask", [False, True])
@pytest.mark.parametrize("flip", [False, True])
def test_cache_round_trip(tmp_path, monkeypatch, workers, with_mask, flip):
    image = Image.new("RGBA", (64, 64), (30, 60, 90, 128))
    image.save(tmp_path / "sample.png")
    metadata = tmp_path / "captions.json"
    metadata.write_text("{}")
    argv = [
        str(tmp_path),
        str(metadata),
        str(tmp_path / "out.json"),
        "local",
        "--max_resolution",
        "64,64",
        "--min_bucket_reso",
        "64",
        "--max_bucket_reso",
        "64",
        "--skip_existing",
    ]
    if flip:
        argv.append("--flip_aug")
    if workers is not None:
        argv.extend(["--max_data_loader_n_workers", str(workers)])
    if with_mask:
        argv.extend(["--alpha_mask", "1"])
    args = prepare.setup_parser().parse_args(argv)
    vae = AutoencoderKL(
        block_out_channels=(8, 8, 8, 8),
        norm_num_groups=4,
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
    )
    monkeypatch.setattr(prepare.model_util, "load_vae", lambda *args: vae)
    monkeypatch.setattr(prepare, "DEVICE", torch.device("cpu"))
    prepare.main(args)
    with np.load(tmp_path / "sample.npz") as data:
        assert data["latents"].shape == (4, 8, 8)
        assert ("latents_flipped" in data) == flip
        if flip:
            assert data["latents_flipped"].shape == (4, 8, 8)
        assert tuple(data["original_size"]) == (64, 64)
        assert data["crop_ltrb"].shape == (4,)
        assert ("alpha_mask" in data) == with_mask
        if with_mask:
            np.testing.assert_allclose(data["alpha_mask"], 128 / 255)
    reader = SdSdxlLatentsCachingStrategy(
        sd=True, cache_to_disk=True, batch_size=1, skip_disk_cache_validity_check=False
    )
    latents, size, crop, flipped, mask = reader.load_latents_from_disk(str(tmp_path / "sample.npz"), (64, 64))
    assert latents.shape == (4, 8, 8)
    assert size == [64, 64]
    assert len(crop) == 4
    assert (flipped is not None) == flip
    assert (mask is not None) == with_mask

    monkeypatch.setattr(vae, "encode", lambda *args: pytest.fail("Existing cache was ignored"))
    prepare.main(args)
