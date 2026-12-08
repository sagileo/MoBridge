import types

import torch

from torch import nn

from mobridge.models.wan21_disentangled import (
    Wan21I2VDisentangledStage1Model, build_wan21_disentangled_mask,
)

from mobridge.models.wan22.action_dit import ActionDiT

from mobridge.models.wan22.lora import inject_video_lora

from mobridge.models.wan22.mot import MoT

from mobridge.models.wan22.wan_video_dit import WanVideoDiT

from mobridge.models.world_latent_mot import WorldLatentMoTConfig

class Codec(nn.Module):
    def prepare_i2v_condition(self, obs, num_frames):
        y = obs.new_zeros(len(obs), 6, num_frames, 1, 1)
        y[:, :4, 0] = 1
        y[:, 4:, 0] = obs[:, :2]
        return dict(i2v_condition=y, clip_feature=obs.flatten(1).mean(1)[:, None, None].expand(-1, 257, 1280))

    def decode_latents(self, z):
        return z.cpu()

def model_and_batch(checkpoint=False, aux_hidden_dim=12):
    common = dict(hidden_dim=12, ffn_dim=24, text_dim=4, freq_dim=8,
                  num_heads=2, attn_head_dim=6, num_layers=2, eps=1e-6,
                  use_gradient_checkpointing=checkpoint)
    video = WanVideoDiT(in_dim=8, out_dim=2, patch_size=(1, 1, 1),
        has_image_input=True, seperated_timestep=False, require_vae_embedding=True,
        require_clip_embedding=True, fuse_vae_embedding_in_latents=False,
        video_attention_mask_mode="bidirectional", **common)
    inject_video_lora(video, rank=2, alpha=2, dropout=0)
    auxiliary = dict(common, hidden_dim=aux_hidden_dim)
    action = ActionDiT(action_dim=3, action_space_ids=("agibot", "egodex"), **auxiliary)
    latent = ActionDiT(action_dim=4, **auxiliary)
    mot = MoT(dict(latent=latent, video=video, action=action), mot_checkpoint_mixed_attn=checkpoint)
    cfg = WorldLatentMoTConfig(action_dim=3, proprio_dim=3, world_latent_dim=4,
        hidden_dim=12, text_dim=4, action_horizon=2, max_action_horizon=2,
        video_sample_stride=1, vae_temporal_downsample_factor=1,
        action_can_see_latent=True, routed_action_io=True,
        action_space_ids=["agibot", "egodex"], stage1_text_dropout_prob=0,
        wan21_i2v={"enabled": True, "checkpoint_dir": "tiny"},
        video_lora={"enabled": True, "rank": 2, "alpha": 2, "dropout": 0},
        disentangled_stage1={"sink_tokens": 0, "latent_dropout_prob": 0,
                            "video_latent_cross_attention": {"enabled": True, "every_n_blocks": 1}})
    model = Wan21I2VDisentangledStage1Model(cfg, nn.ModuleDict(), Codec(), nn.Linear(3, 16),
        latent, video, action, mot, nn.ModuleDict({s: nn.Linear(3, 4) for s in cfg.action_space_ids}))
    def teacher(self, batch, detach):
        self._prepare_video_image_condition(batch["obs"])
        z = self.compressor(batch["teacher_input"]).reshape(-1, 4, 4)
        return z.detach() if detach else z, batch["video_target"], 2, 2
    model._teacher_latent = types.MethodType(teacher, model)
    batch = dict(context=torch.randn(2, 3, 4), context_mask=torch.tensor([[True, True, False]] * 2),
        empty_context=torch.zeros(1, 3, 4), empty_context_mask=torch.ones(1, 3, dtype=torch.bool),
        source=["agibot", "egodex"], proprio=torch.randn(2, 1, 3),
        proprio_mask=torch.ones(2, 1, 3, dtype=torch.bool),
        actions=torch.randn(2, 2, 3), action_valid_mask=torch.ones(2, 2, 3, dtype=torch.bool),
        camera=torch.randn(2, 2, 9), camera_valid_mask=torch.ones(2, 2, 9, dtype=torch.bool),
        image_is_pad=torch.zeros(2, 3, dtype=torch.bool), action_is_pad=torch.zeros(2, 2, dtype=torch.bool),
        action_dim_is_pad=torch.zeros(2, 3, dtype=torch.bool), teacher_input=torch.randn(2, 3),
        video_target=torch.randn(2, 2, 3, 1, 1), obs=torch.randn(2, 3, 1, 1))
    return model, batch
