import types

import torch

from torch import nn

from test_shared_tcp_mano_cross_model import fixture

from mobridge.models.disentangled_stage1 import GroupedQFormerCompressor

def long_model(checkpoint=False):
    model, batch = fixture(checkpoint)
    del model._teacher_latent  # Exercise the real teacher routing, not old tiny fixture's shortcut.
    model.cfg.action_horizon = model.cfg.max_action_horizon = model.horizon = 60
    model.cfg.stage1_text_dropout_prob = .1
    model.cfg.disentangled_stage1["long_sequence"] = dict(enabled=True,
        protocol="chunk13_joint61_v1", reference_text_policy="always_empty_v1",
        encoder_chunk_horizon=12, num_encoder_chunks=5, generation_horizon=60,
        encoder_batch_chunk_size=0)
    model.long_sequence_options = model.cfg.disentangled_stage1["long_sequence"]
    model.cfg.disentangled_stage1.update(motion_tokens=12, camera_tokens=12)
    model.group_slices = {"motion": slice(0, 60), "camera": slice(60, 120)}
    model.shared_tcp_mano_options["temporal_sampling"] = "shared_tcp_mano_source_rate61_v1"
    model.cfg.disentangled_stage1["shared_tcp_mano_fm"] = dict(model.shared_tcp_mano_options)
    model.featuremask_options = dict(enabled=True, mode="dual", probability=1.)
    model.compressor = GroupedQFormerCompressor(rae_dim=4, wan_dim=3, hidden_dim=12,
        output_dim=4, num_layers=1, nheads=2, dim_feedforward=24, action_horizon=12,
        sink_tokens=0, video_sample_stride=1, vae_temporal_downsample_factor=4,
        primary_vision_name="dino_video", vae_patch_size=2)
    class VFM(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(()), requires_grad=False)
            self.calls = 0
        def encode_targets(self, obs, future):
            self.calls += 1
            z = torch.cat((obs[:, None], future), 1)[:, ::4, :, ::8, ::8].transpose(1, 2)
            return z * self.scale, z * self.scale
    class Vision(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(3, 4).requires_grad_(False)
        def forward(self, obs, future):
            return self.proj(torch.cat((obs[:, None], future), 1).mean((-1, -2)))
    model.wan_vfm = VFM()
    model.raev2 = nn.ModuleDict({"dino_video": Vision()})
    original_prepare = model.wan_vae.prepare_i2v_condition
    def prepare_image(self, obs, count):
        return original_prepare(obs.mean((-1, -2), keepdim=True), count)
    model.wan_vae.prepare_i2v_condition = types.MethodType(prepare_image, model.wan_vae)
    def target_and_image(self, obs, future):
        self._prepare_video_image_condition(obs)
        return torch.cat((obs[:, None], future), 1)[:, ::4, :2].mean((-1, -2), keepdim=True).transpose(1, 2)
    model._prepare_video_target_and_image_condition = types.MethodType(target_and_image, model)
    b = len(batch["source"])
    for name in ("actions", "action_valid_mask", "action_confidence", "camera", "camera_valid_mask", "action_is_pad"):
        value = batch[name]
        batch[name] = value.repeat(1, 5, *([1] * (value.ndim - 2)))
    batch["obs"] = torch.randn(b, 3, 32, 32)
    batch["future_obs"] = torch.randn(b, 60, 3, 32, 32)
    batch["image_is_pad"] = torch.zeros(b, 61, dtype=torch.bool)
    fps = torch.tensor([30., 30., 7.5, 7.5, 7.5])
    batch["frame_times_sec"] = torch.arange(61)[None] / fps[:, None]
    body = torch.zeros(b, 61, 32, 32, dtype=torch.bool)
    body[:, :, 12:20, 12:20] = True
    batch.update(body_mask=body, hand_mask=body,
        tcp_center_uv=torch.full((b, 61, 2, 2), 16.),
        tcp_center_valid=torch.ones(b, 61, 2, dtype=torch.bool))
    for name in ("actions", "action_valid_mask", "action_confidence", "action_is_pad"):
        value = batch["cross_pair"][name]
        batch["cross_pair"][name] = value.repeat(1, 5, *([1] * (value.ndim - 2)))
    return model, batch
