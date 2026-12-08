"""Native Wan2.1 I2V with an isolated, weight-shared reference image stream.

R is conditioning for the sequence experts, never a denoising target. G is the
complete native I2V trajectory, including its noisy first frame. Both streams
use the same VideoDiT and adapters in one batched MoT forward.
"""
from __future__ import annotations

import logging
import os

import torch

from .disentangled_stage1 import DisentangledStage1Model, build_disentangled_attention_mask
from .physical_time import concat_rope, model_time_config, video_rope
from .reference_text import empty_reference_enabled
from .wan22.wan_video_dit import SegmentedTimeModulation

logger = logging.getLogger(__name__)


def build_wan21_disentangled_mask(*, horizon, video_seq_len, reference_tokens,
                                  latent_keep=None, drop_motion=False,
                                  drop_camera=False, device=None):
    if video_seq_len <= reference_tokens or reference_tokens <= 0:
        raise ValueError("Native I2V needs independent reference and generation tokens")
    mask = build_disentangled_attention_mask(
        horizon=horizon, sink_tokens=0, video_seq_len=video_seq_len,
        video_tokens_per_frame=reference_tokens, latent_keep=latent_keep,
        drop_motion=drop_motion, drop_camera=drop_camera, device=device,
        video_latent_self_attention=False)
    nz = 2 * horizon
    # Legacy 'future' rows are now ALL G rows, including G0. Unlike the legacy
    # clean-prefix stream, G never reads R: preserve the native I2V softmax.
    mask[..., nz + reference_tokens:nz + video_seq_len, nz:nz + reference_tokens] = False
    return mask


def merge_reference_generation(reference, generation):
    """Share one expert while retaining separate timesteps and native G grid."""
    nr, ng = reference["tokens"].shape[1], generation["tokens"].shape[1]
    if nr != generation["meta"]["tokens_per_frame"]:
        raise ValueError("Reference must contain exactly one matching spatial frame")
    state = dict(generation)
    state["tokens"] = torch.cat((reference["tokens"], generation["tokens"]), dim=1)
    state["freqs"] = concat_rope((reference["freqs"], generation["freqs"]))
    if any(item["t"].ndim != 2 or item["t_mod"].ndim != 3
           for item in (reference, generation)):
        raise ValueError("Native R/G streams require global (not per-token) timesteps")
    # Do not materialize [B, R+G, 6, D]. R and G each have one global time;
    # the MoT broadcasts these two compact values within its layer boundary.
    state["t_mod"] = SegmentedTimeModulation(
        torch.stack((reference["t_mod"], generation["t_mod"]), dim=1), (nr, ng))
    # post_dit discards R, so only G's global head modulation is needed.
    state["t"] = generation["t"]
    state["context_mask"] = torch.cat((reference["context_mask"], generation["context_mask"]), dim=-2)
    state["meta"] = dict(generation["meta"], reference_token_count=nr)
    return state


class Wan21I2VDisentangledStage1Model(DisentangledStage1Model):
    native_i2v = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.sink_tokens or not self.mot.video_latent_cross_attention:
            raise ValueError("Native I2V requires sinkless motion/camera sparse-CA topology")
        if (self.cfg.disentangled_stage1.get("geometry_control") or {}).get("enabled", False):
            raise ValueError("Native I2V dualmask task does not implement geometry control")
        preservation = dict(self.cfg.disentangled_stage1.get("wan_native_preservation") or {})
        self.wan_native_preservation = bool(preservation.get("enabled", False))
        if self.wan_native_preservation:
            if (set(preservation) - {"enabled", "protocol", "text_tokens"}
                    or preservation.get("protocol") != "wan_native_zero_state_v1"
                    or int(preservation.get("text_tokens", 512)) != 512):
                raise ValueError("Native preservation requires wan_native_zero_state_v1 and 512 text slots")
            clock = model_time_config(self)
            if clock is None or clock["protocol"] != "wan_native_grid_v1":
                raise ValueError("Native preservation requires wan_native_grid_v1 RoPE")
            if not self.cfg.use_embodiment_context or self.proprio_encoder is None:
                raise ValueError("Native preservation requires explicit embodiment and proprio interfaces")
            for block in self.video_expert.blocks:
                block.cross_attn.enable_grouped_state_attention(text_tokens=512)
            self.video_expert.native_timestep_fp32 = True
        self._i2v_condition = None
        self._reference_sequence_context = None
        if empty_reference_enabled(self.cfg) and not self.wan_native_preservation:
            raise ValueError("Empty reference text requires native zero-state conditioning")
        merge_vae = os.environ.get("MOBRIDGE_WAN21_MERGE_VAE_ENCODING", "1")
        if merge_vae not in {"0", "1"}:
            raise ValueError("MOBRIDGE_WAN21_MERGE_VAE_ENCODING must be 0 or 1")
        self._merge_native_vae_encoding = merge_vae == "1"
        logger.info("Native Wan2.1 target/condition VAE batching: merged=%s encode_batch_size=%d (0=full paired batch)",
                    self._merge_native_vae_encoding, int(getattr(self.wan_vae, "encode_batch_size", 0)))

    def _batch_context(self, batch, p_empty):
        context, mask, dropped = super()._batch_context(batch, p_empty)
        if getattr(self, "wan_native_preservation", False):
            if batch["context"].shape[1] != 512:
                raise ValueError("Native preservation requires a checked 512-token text cache")
            # Parent produces [body, text512, optional proprio]. Keep the
            # genuine text mask for auxiliary experts; only VideoDiT consumes
            # native Wan zero padding. No state token enters text softmax.
            context = torch.cat((context[:, 1:513], context[:, 513:], context[:, :1]), dim=1)
            mask = torch.cat((mask[:, 1:513], mask[:, 513:], mask[:, :1]), dim=1)
        if empty_reference_enabled(self.cfg):
            # Reuse the actual self state projections (including their graph),
            # but never the selected/dropped caption. Explicit reference_empty
            # fields let inference use a negative prompt without changing R.
            empty = batch.get("reference_empty_context", batch.get("empty_context"))
            empty_mask = batch.get("reference_empty_context_mask", batch.get("empty_context_mask"))
            if empty is None or empty_mask is None:
                raise ValueError("Empty reference conditioning requires real empty-T5 embeddings and mask")
            empty = empty.to(device=context.device, dtype=context.dtype)
            empty_mask = empty_mask.to(device=mask.device, dtype=torch.bool)
            if empty.ndim != 3 or empty.shape[1:] != context[:, :512].shape[1:]:
                raise ValueError("Reference empty-T5 must use the checked 512-token text protocol")
            if empty_mask.shape != empty.shape[:2] or empty.shape[0] not in (1, len(context)):
                raise ValueError("Reference empty-T5 batch/mask mismatch")
            empty = empty.expand(len(context), -1, -1)
            empty_mask = empty_mask.expand(len(context), -1)
            self._reference_sequence_context = (
                torch.cat((empty, context[:, 512:]), dim=1),
                torch.cat((empty_mask, mask[:, 512:]), dim=1))
        return context, mask, dropped

    def _native_video_context(self, context, context_mask):
        if not self.wan_native_preservation:
            return context, context_mask
        if context.shape[1] not in (513, 514) or context_mask.shape != context.shape[:2]:
            raise ValueError("Native video context must be text512 plus body and optional proprio")
        # Official Wan pads *before* text_embedding and does not mask these
        # padding positions in DiT. Never mutate the shared auxiliary context.
        text = context[:, :512].masked_fill(~context_mask[:, :512, None], 0)
        context = torch.cat((text, context[:, 512:]), dim=1)
        mask = torch.cat((torch.ones_like(context_mask[:, :512]), context_mask[:, 512:]), dim=1)
        return context, mask

    def configure_trainable(self):
        super().configure_trainable()
        from .wan22.lora import configure_video_lora_trainable
        configure_video_lora_trainable(self.video_expert)
        wan_vfm = getattr(self, "wan_vfm", None)
        if wan_vfm is not None:
            wan_vfm.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        wan_vfm = getattr(self, "wan_vfm", None)
        if wan_vfm is not None:
            wan_vfm.eval()
        return self

    @torch.no_grad()
    def _prepare_video_image_condition(self, decoder_obs):
        from .long_sequence import highres_dualview, DECODER_HW, decoder_pixels
        if highres_dualview(self):
            if decoder_obs.ndim != 4 or tuple(decoder_obs.shape[1:]) != (3, *DECODER_HW):
                raise ValueError("High-resolution native I2V needs decoder RGB at 480x832")
            decoder_obs = decoder_pixels(decoder_obs, self.device)
        self._i2v_condition = self.wan_vae.prepare_i2v_condition(
            decoder_obs, self.horizon // int(self.cfg.video_sample_stride) + 1)

    @torch.no_grad()
    def _prepare_video_target_and_image_condition(self, decoder_obs, decoder_future_obs):
        """Training-only native codec batching, retaining inference's API."""
        frames = self.horizon // int(self.cfg.video_sample_stride) + 1
        if decoder_future_obs.shape[1] + 1 != frames:
            raise ValueError("Decoder target frame count does not match native I2V horizon")
        joint_encode = getattr(self.wan_vae, "encode_targets_with_i2v_condition", None)
        if self._merge_native_vae_encoding and callable(joint_encode):
            target, self._i2v_condition = joint_encode(decoder_obs, decoder_future_obs)
        else:
            # Programmatic/test codecs and external wrappers retain the
            # established separate interface and first-image hook.
            _, target = self.wan_vae.encode_targets(decoder_obs, decoder_future_obs)
            self._prepare_video_image_condition(decoder_obs)
        return target

    @torch.no_grad()
    def prepare_inference_image_condition(self, obs):
        """Call-scoped target image conditioning."""
        self._prepare_video_image_condition(obs.to(self.device))
        inference_tensor = torch.is_inference(obs)
        return {
            "image": obs,
            "image_version": None if inference_tensor else obs._version,
            "image_snapshot": obs.detach().clone() if inference_tensor else None,
            "condition": self._i2v_condition,
            "num_frames": self.horizon // int(self.cfg.video_sample_stride) + 1,
        }

    def _encode_inference_first_frame(self, obs, supplied=None, image_condition=None):
        if image_condition is None:
            self._prepare_video_image_condition(obs.to(self.device))
        else:
            same_image = image_condition["image"] is obs
            if same_image:
                if image_condition["image_version"] is None:
                    same_image = torch.equal(image_condition["image_snapshot"], obs)
                else:
                    same_image = image_condition["image_version"] == obs._version
            if (not same_image
                    or image_condition["num_frames"] != self.horizon // int(self.cfg.video_sample_stride) + 1):
                raise ValueError("Cached I2V condition belongs to another or modified target image")
            self._i2v_condition = image_condition["condition"]
        first = self._i2v_condition["i2v_condition"][:, 4:, :1]
        if supplied is not None:
            supplied = supplied.to(first)
            if supplied.shape != first.shape or not torch.allclose(supplied, first, atol=1e-3, rtol=1e-3):
                raise ValueError("Supplied first-frame latent does not match the native I2V image condition")
        return first

    def _sample_video_flow_pair(self, video_target, video_transition_count):
        if video_target.shape[2] != video_transition_count + 1:
            raise ValueError("Native video target must include its first frame")
        if self.wan_native_preservation:
            # Preserve the sampled schedule value through sinusoidal encoding.
            # BF16 time quantization near 1000 otherwise merges distinct steps.
            from mobridge.core.flow_matching import FlowMatchingPair
            steps = int(self.cfg.flow_num_train_timesteps)
            ids = torch.randint(steps, (len(video_target),), device=video_target.device)
            u = 1 - ids.float() / steps
            shift = float(self.cfg.flow_train_shift)
            sigma = shift * u / (1 + (shift - 1) * u)
            noise = torch.randn_like(video_target)
            scale = sigma.reshape(-1, *([1] * (video_target.ndim - 1)))
            noisy = ((1 - scale) * video_target.float() + scale * noise.float()).to(video_target.dtype)
            return FlowMatchingPair(noisy=noisy, timestep=sigma * steps,
                target_velocity=noise - video_target, noise=noise), 0
        return self._sample_flow_pair(video_target), 0

    def extract_latent_groups(self, *args, **kwargs):
        previous = getattr(self, "_i2v_features_only", False)
        self._i2v_features_only = True
        try:
            return super().extract_latent_groups(*args, **kwargs)
        finally:
            self._i2v_features_only = previous

    def extract_latent_groups_comparison(self, *args, **kwargs):
        previous = getattr(self, "_i2v_features_only", False)
        self._i2v_features_only = True
        try:
            return super().extract_latent_groups_comparison(*args, **kwargs)
        finally:
            self._i2v_features_only = previous

    def _video_pre_dit(self, latents, timestep, context, context_mask, *, frame_times_sec=None):
        if self._i2v_condition is None:
            raise RuntimeError("Native I2V needs the exact decoder/reference image condition")
        batch = latents.shape[0]
        clock = model_time_config(self)
        if clock is not None and (frame_times_sec is None or len(frame_times_sec) != batch):
            raise ValueError("physical_time_v1 video state requires its per-sample frame_times_sec")
        dtype = self.video_expert.patch_embedding.weight.dtype
        def repeated(value):
            if batch % value.shape[0]:
                raise ValueError("I2V condition cannot be broadcast to this CFG batch")
            return value.repeat(batch // value.shape[0], *([1] * (value.ndim - 1))).to(
                device=latents.device, dtype=dtype)
        y = repeated(self._i2v_condition["i2v_condition"])
        clip = repeated(self._i2v_condition["clip_feature"])
        if latents.shape[2] == 1:
            # Action-only inference still builds G0, isolated from the action
            # prefix. No target future is ever required.
            y = y[:, :, :1]
        if y.shape[2:] != latents.shape[2:]:
            raise ValueError("I2V conditioning and generation grid differ")
        video_context, video_context_mask = self._native_video_context(context, context_mask)
        common = dict(context=video_context.to(dtype), context_mask=video_context_mask,
                      clip_feature=clip, fuse_vae_embedding_in_latents=False)
        reference_common = common
        reference_sequence = None
        if empty_reference_enabled(self.cfg):
            if self._reference_sequence_context is None:
                raise ValueError("Prepare explicit empty reference context before native video states")
            raw_context, raw_mask = self._reference_sequence_context
            if batch % len(raw_context):
                raise ValueError("Reference text/state condition cannot be broadcast to CFG batch")
            copies = batch // len(raw_context)
            raw_context = raw_context.repeat(copies, 1, 1)
            raw_mask = raw_mask.repeat(copies, 1)
            reference_sequence = (raw_context, raw_mask)
            reference_context, reference_mask = self._native_video_context(raw_context, raw_mask)
            reference_common = dict(common, context=reference_context.to(dtype), context_mask=reference_mask)
        video_timestep = timestep.float() if self.wan_native_preservation else timestep.to(dtype)
        g = self.video_expert.pre_dit(x=latents.to(dtype), timestep=video_timestep,
                                     i2v_condition=y, **common)
        r = self.video_expert.pre_dit(x=y[:, 4:, :1], timestep=torch.zeros_like(timestep).to(dtype),
                                     i2v_condition=y[:, :, :1], **reference_common)
        if clock is not None:
            for state in (r, g):
                state["freqs"] = video_rope(self.video_expert, state["meta"]["grid_size"],
                    frame_times_sec, clock, video_sample_stride=int(self.cfg.video_sample_stride))
        state = merge_reference_generation(r, g)
        if reference_sequence is not None:
            state["context_segments"] = tuple(
                dict(context=item["context"], mask=item["context_mask"]) for item in (r, g))
            state["reference_sequence_context"] = reference_sequence
        return state

    def _cross_pair_reference_state(self, first, context, context_mask, *, image_condition=None):
        """Native R only, with explicit call-local B image/CLIP conditioning.

        Never overwrite `_i2v_condition`: the self-reconstruction graph can
        still be awaiting its checkpoint backward replay when this runs.
        """
        if image_condition is None:
            raise ValueError("Cross-pair native I2V requires B's explicit image condition")
        dtype = self.video_expert.patch_embedding.weight.dtype
        y = image_condition["i2v_condition"][:, :, :1].to(device=first.device, dtype=dtype)
        clip = image_condition["clip_feature"].to(device=first.device, dtype=dtype)
        if y.shape[0] != len(first) or clip.shape[0] != len(first) or first.shape[2] != 1:
            raise ValueError("Cross-pair native reference must contain exactly B's first frame")
        context, context_mask = self._native_video_context(context, context_mask)
        state = self.video_expert.pre_dit(
            x=first.to(dtype), timestep=torch.zeros(len(first), device=first.device, dtype=dtype),
            context=context.to(dtype), context_mask=context_mask, i2v_condition=y,
            clip_feature=clip, fuse_vae_embedding_in_latents=False)
        return state

    def _build_mot_attention_mask(self, pre_states, seq_lens, device):
        if list(pre_states) != ["latent", "video", "action"]:
            raise ValueError("Native I2V expert order must be latent/video/action")
        if seq_lens["latent"] != 2 * self.horizon or seq_lens["action"] != 2 * self.horizon:
            raise ValueError("Native I2V grouped token lengths differ")
        latent = pre_states["latent"]
        return build_wan21_disentangled_mask(
            horizon=self.horizon, video_seq_len=seq_lens["video"],
            reference_tokens=pre_states["video"]["meta"]["reference_token_count"],
            latent_keep=latent.get("latent_keep"), drop_motion=latent.get("drop_motion", False),
            drop_camera=latent.get("drop_camera", False), device=device)

    def _video_latent_ca_mask(self, pre_states):
        mask = super()._video_latent_ca_mask(pre_states)
        meta = pre_states["video"]["meta"]
        # Neither R nor the noisy G0 gets a direct control residual. G0 remains
        # bidirectional within G, exactly as in the native I2V backbone.
        mask[:, :meta["reference_token_count"] + meta["tokens_per_frame"]] = False
        if getattr(self, "long_sequence_options", None) is not None:
            from .long_sequence import local_video_latent_mask
            mask = mask & local_video_latent_mask(video_tokens=mask.shape[1],
                reference_tokens=meta["reference_token_count"],
                tokens_per_frame=meta["tokens_per_frame"], horizon=self.horizon,
                device=mask.device)[None]
        return mask

    def forward(self, batch):
        try:
            return super().forward(batch)
        finally:
            self._i2v_condition = None
            self._reference_sequence_context = None

    def infer_eval_batch(self, batch, *args, **kwargs):
        try:
            return super().infer_eval_batch(batch, *args, **kwargs)
        finally:
            self._i2v_condition = None
            self._reference_sequence_context = None

    def infer_cfg_comparison(self, batch, *args, **kwargs):
        try:
            return super().infer_cfg_comparison(batch, *args, **kwargs)
        finally:
            self._i2v_condition = None
            self._reference_sequence_context = None
