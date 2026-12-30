import argparse

import torch
from transformers import CLIPTextConfig, CLIPTextModel, T5Config, T5EncoderModel

from flux_train_network import FluxNetworkTrainer
from library.clip_text_model import wrap_clip_text_model


def test_frozen_t5_has_no_dropout_with_gradient_checkpointing():
    clip_config = CLIPTextConfig(vocab_size=32, hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2)
    clip_l = wrap_clip_text_model(CLIPTextModel(clip_config)).eval()
    t5xxl = T5EncoderModel(T5Config(vocab_size=32, d_model=16, d_kv=8, d_ff=16, num_layers=1, num_heads=2, dropout_rate=0.1)).eval()
    trainer = FluxNetworkTrainer()
    trainer.train_clip_l, trainer.train_t5xxl = True, False

    trainer.prepare_text_encoders_grad_ckpt(argparse.Namespace(), [clip_l, t5xxl])

    assert clip_l.training
    input_ids = torch.arange(8)[None]
    with torch.no_grad():
        assert torch.equal(t5xxl(input_ids)[0], t5xxl(input_ids)[0])
