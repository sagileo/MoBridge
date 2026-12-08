import types

import torch

from torch import nn

from mobridge.core.shared_tcp_mano import (
    ACTION_DIM, PROPRIO_DIM, PROTOCOL, TCP_DIMS, GRIP_DIMS,
    action_structure_mask, sanitize_action, sanitize_action_pair, clean_endpoint,
    pca_from_axis_angle, decode_shared_tcp_mano_action, get_mano_decoder,
)

from mobridge.models.shared_tcp_mano_fm import (
    SharedTCPManoActionIO, SharedTCPManoFMStage1Model,
    grouped_action_flow_loss, validate_shared_tcp_mano_config,
)

def tiny_model(*, checkpoint=False, native_preservation=False, stride=4, horizon=32):
    from mobridge.models.disentangled_stage1 import GroupedQFormerCompressor
    from mobridge.models.embodiment_routing import SHARED_HUMAN_ROUTES, SHARED_HUMAN_EMBODIMENT_IDS
    from mobridge.models.wan22.action_dit import ActionDiT
    from mobridge.models.wan22.wan_video_dit import WanVideoDiT
    from mobridge.models.wan22.mot import MoT
    from mobridge.models.wan22.lora import inject_video_lora
    from mobridge.models.world_latent_mot import WorldLatentMoTConfig
    torch.manual_seed(41)
    common = dict(hidden_dim=12, ffn_dim=24, text_dim=4, freq_dim=8,
        num_heads=2, attn_head_dim=6, num_layers=1, eps=1e-6,
        use_gradient_checkpointing=checkpoint)
    video = WanVideoDiT(in_dim=8, out_dim=2, patch_size=(1, 1, 1),
        has_image_input=True, seperated_timestep=False, require_vae_embedding=True,
        require_clip_embedding=True, fuse_vae_embedding_in_latents=False,
        video_attention_mask_mode="bidirectional", **common)
    inject_video_lora(video, rank=2, alpha=2, dropout=0.)
    routes = ("human", "agibot", "realsource", "galaxea_r1lite")
    sources = ("egodex", "egovid", "agibot", "realsource", "galaxea_r1lite")
    action = ActionDiT(action_dim=ACTION_DIM, action_space_ids=routes, **common)
    latent = ActionDiT(action_dim=4, **common)
    mot = MoT(dict(latent=latent, video=video, action=action), mot_checkpoint_mixed_attn=checkpoint)
    options = dict(sink_tokens=0, latent_dropout_prob=0,
        physical_time=dict(enabled=True, protocol="physical_time_v1", reference_fps=30., temporal_compression=4),
        cross_pair=dict(enabled=True, train_enabled=False, eval_pairs_per_direction=0,
                        human_interface_protocol="shared_human_v1"),
        source_action_space_ids=dict(SHARED_HUMAN_ROUTES),
        shared_tcp_mano_fm=dict(enabled=True, protocol=PROTOCOL, mano_loss_weight=1.),
        video_latent_cross_attention=dict(enabled=True, every_n_blocks=1))
    if horizon == 12:
        options["shared_tcp_mano_fm"]["temporal_sampling"] = "shared_tcp_mano_source_rate13_v1"
    if native_preservation:
        options["physical_time"] = dict(enabled=True, protocol="wan_native_grid_v1",
                                        temporal_compression=4, video_sample_stride=stride)
        options["wan_native_preservation"] = dict(enabled=True, protocol="wan_native_zero_state_v1", text_tokens=512)
    cfg = WorldLatentMoTConfig(action_dim=ACTION_DIM, proprio_dim=PROPRIO_DIM,
        world_latent_dim=4, hidden_dim=12, text_dim=4, action_horizon=horizon, max_action_horizon=horizon,
        video_sample_stride=stride, vae_temporal_downsample_factor=4,
        action_can_see_latent=True, routed_action_io=True, action_space_ids=list(routes),
        stage1_text_dropout_prob=0, use_embodiment_context=True, num_embodiment_embeddings=4,
        embodiment_source_ids=dict(SHARED_HUMAN_EMBODIMENT_IDS),
        wan21_i2v=dict(enabled=True, checkpoint_dir="tiny"),
        video_lora=dict(enabled=True, rank=2, alpha=2, dropout=0), disentangled_stage1=options)
    class Codec(nn.Module):
        def prepare_i2v_condition(self, obs, num_frames):
            y = obs.new_zeros(len(obs), 6, (num_frames - 1) // 4 + 1, 1, 1)
            y[:, :4, 0] = 1
            y[:, 4:, 0] = obs[:, :2]
            return dict(i2v_condition=y,
                clip_feature=obs.flatten(1).mean(1)[:, None, None].expand(-1, 257, 1280))
        def decode_latents(self, z):
            return z.cpu()
    compressor = GroupedQFormerCompressor(rae_dim=4, wan_dim=None, hidden_dim=12,
        output_dim=4, num_layers=1, nheads=2, dim_feedforward=24, action_horizon=horizon,
        sink_tokens=0, video_sample_stride=stride, vae_temporal_downsample_factor=4)
    transitions = horizon // (stride * 4)
    rgb_frames = horizon // stride + 1
    model = SharedTCPManoFMStage1Model(cfg, nn.ModuleDict(), Codec(), compressor,
        latent, video, action, mot, nn.ModuleDict({route: nn.Linear(PROPRIO_DIM, 4) for route in routes}))
    def teacher(self, batch, detach):
        self._prepare_video_image_condition(batch["obs"])
        features = {"vision": batch["teacher_features"]}
        z = self.compressor(None, None, horizon, transitions, feature_sources=features,
                           motion_feature_sources={"vision": features["vision"] * .5},
                           camera_feature_sources={"vision": -features["vision"]})
        return z.detach() if detach else z, batch["video_target"], horizon, transitions
    model._teacher_latent = types.MethodType(teacher, model)
    b, text_length = len(sources), 512 if native_preservation else 3
    # The short task preserves human FPS and samples both robot rates at 7.5 FPS.
    # Exercise mixed-source clocks, rather than letting a batch-global clock pass.
    fps = torch.tensor((30., 30., 7.5, 7.5, 7.5)) if horizon == 12 else torch.full((b,), 30.)
    batch = dict(source=list(sources), context=torch.randn(b, text_length, 4),
        context_mask=torch.arange(text_length)[None].expand(b, -1) < 2,
        empty_context=torch.zeros(1, text_length, 4),
        empty_context_mask=torch.arange(text_length)[None] < 1,
        actions=torch.randn(b, horizon, ACTION_DIM),
        action_valid_mask=torch.ones(b, horizon, ACTION_DIM, dtype=torch.bool),
        action_dim_is_pad=torch.zeros(b, ACTION_DIM, dtype=torch.bool),
        action_confidence=torch.ones(b, horizon, ACTION_DIM),
        proprio=torch.randn(b, 1, PROPRIO_DIM),
        proprio_mask=torch.ones(b, 1, PROPRIO_DIM, dtype=torch.bool),
        camera=torch.randn(b, horizon, 9), camera_valid_mask=torch.ones(b, horizon, 9, dtype=torch.bool),
        image_is_pad=torch.zeros(b, rgb_frames, dtype=torch.bool), action_is_pad=torch.zeros(b, horizon, dtype=torch.bool),
        teacher_features=torch.randn(b, (transitions+1)*3, 4), video_target=torch.randn(b, 2, transitions+1, 1, 1),
        obs=torch.randn(b, 3, 1, 1), future_obs=torch.randn(b, rgb_frames-1, 3, 1, 1),
        frame_times_sec=torch.arange(horizon+1).float()[None] / fps[:, None])
    batch["proprio"][:, :, 100:] = 1
    return model, batch
