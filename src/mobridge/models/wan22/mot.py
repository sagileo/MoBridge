from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn

from .wan_video_dit import flash_attention, modulate, rope_apply, SegmentedTimeModulation
from .sparse_video_latent_ca import VideoLatentCrossAttention
from mobridge.utils.logging_config import get_logger

logger = get_logger(__name__)


class MoT(nn.Module):
    def __init__(
        self,
        mixtures: Dict[str, nn.Module],
        mot_checkpoint_mixed_attn: bool = True,
    ):
        super().__init__()
        if not mixtures:
            raise ValueError("`mixtures` cannot be empty.")
        if "video" not in mixtures and "deploy_video" not in mixtures:
            raise ValueError(
                "`mixtures` must include a 'video' or 'deploy_video' expert."
            )

        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = list(self.mixtures.keys())
        self.mot_checkpoint_mixed_attn = mot_checkpoint_mixed_attn
        # Empty by default: legacy models acquire no parameters/state keys.
        self.video_latent_cross_attention = nn.ModuleDict()
        self.video_latent_cross_attention_every_n_blocks = None
        if mot_checkpoint_mixed_attn:
            logger.info("Using gradient checkpointing for mixture attention. This will save memory but use more computation.")

        first_expert = self.mixtures[self.expert_order[0]]
        self.num_layers = len(first_expert.blocks)
        self.num_heads = first_expert.num_heads
        self.attn_head_dim = first_expert.attn_head_dim

        for name in self.expert_order[1:]:
            expert = self.mixtures[name]
            if len(expert.blocks) != self.num_layers:
                raise ValueError(
                    f"All experts must have same number of layers; got {self.num_layers} and {len(expert.blocks)}"
                )
            if expert.num_heads != self.num_heads:
                raise ValueError(
                    f"All experts must have same num_heads; got {self.num_heads} and {expert.num_heads}"
                )
            if expert.attn_head_dim != self.attn_head_dim:
                raise ValueError(
                    "All experts must have same attn_head_dim; "
                    f"got {self.attn_head_dim} and {expert.attn_head_dim}"
                )
        
        logger.info(f"Initialized MoT with experts: {self.expert_order}, num_layers={self.num_layers}")
        for name in self.expert_order:
            expert = self.mixtures[name]
            logger.info(f"  Expert '{name}': num_params={sum(p.numel() for p in expert.parameters()) / 1e9:.2f} B")

    def enable_video_latent_cross_attention(self, every_n_blocks: int = 4) -> None:
        """Add zero-gated CA after blocks N, 2N, ... (one-based numbering)."""
        if self.video_latent_cross_attention:
            raise ValueError("Video/latent cross-attention is already enabled")
        if (isinstance(every_n_blocks, bool) or not isinstance(every_n_blocks, int)
                or not 1 <= every_n_blocks <= self.num_layers):
            raise ValueError("every_n_blocks must be an integer in [1, num_layers]")
        if "video" not in self.mixtures or "latent" not in self.mixtures:
            raise ValueError("Video/latent cross-attention requires both video and latent experts")
        video, latent = self.mixtures["video"], self.mixtures["latent"]
        video_dim = video.blocks[0].self_attn.q.in_features
        latent_dim = latent.blocks[0].self_attn.q.in_features
        probe = next(video.parameters())
        eps = video.blocks[0].norm3.eps
        modules = {
            str(layer): VideoLatentCrossAttention(
                video_dim, latent_dim, self.num_heads, self.attn_head_dim, eps=eps
            ).to(device=probe.device, dtype=probe.dtype).train(self.training)
            for layer in range(every_n_blocks - 1, self.num_layers, every_n_blocks)
        }
        self.video_latent_cross_attention.update(modules)
        self.video_latent_cross_attention_every_n_blocks = every_n_blocks

    def _reject_sparse_cross_attention_cache(self) -> None:
        self._reject_native_i2v_cache()
        if self.video_latent_cross_attention:
            raise ValueError(
                "Cached MoT execution is unsupported with video/latent cross-attention; "
                "use the full forward path with video_latent_attention_mask"
            )

    def _reject_native_i2v_cache(self) -> None:
        if any(bool(getattr(expert, "has_image_input", False)) for expert in self.mixtures.values()):
            raise ValueError(
                "Native I2V MoT caching is unsupported, including geometry_cache=True; "
                "use the full R/G forward with separate image/text attention"
            )

    def _apply_video_latent_cross_attention(
        self, layer_idx: int, tokens_all: Dict[str, torch.Tensor],
        freqs_all: Dict[str, torch.Tensor], attention_mask: torch.Tensor,
    ) -> None:
        key = str(layer_idx)
        if key not in self.video_latent_cross_attention:
            return
        module = self.video_latent_cross_attention[key]
        args = (tokens_all["video"], tokens_all["latent"],
                freqs_all["video"], freqs_all["latent"], attention_mask)
        use_checkpoint = self.mot_checkpoint_mixed_attn or any(
            bool(getattr(self.mixtures[name], "use_gradient_checkpointing", False))
            for name in ("video", "latent")
        )
        if self.training and use_checkpoint:
            tokens_all["video"] = torch.utils.checkpoint.checkpoint(
                module, *args, use_reentrant=False)
        else:
            tokens_all["video"] = module(*args)

    @staticmethod
    def _validate_square_mask(mask: torch.Tensor, batch: int, length: int) -> None:
        if not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3):
            raise ValueError("attention_mask must be [S,S] or [B,S,S]")
        if tuple(mask.shape[-2:]) != (length, length) or (mask.ndim == 3 and mask.shape[0] != batch):
            raise ValueError(
                f"attention_mask shape {tuple(mask.shape)} does not match batch={batch}, length={length}"
            )

    def _apply_cached_video_latent_cross_attention(
        self, layer_idx: int, video: torch.Tensor, video_freqs: torch.Tensor,
        layer_cache: dict, attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        key = str(layer_idx)
        if key not in self.video_latent_cross_attention:
            return video
        if "video_latent_k" not in layer_cache or "video_latent_v" not in layer_cache:
            raise ValueError("Geometry prefix cache lacks post-block video/latent CA keys")
        module = self.video_latent_cross_attention[key]
        args = (video, video_freqs, layer_cache["video_latent_k"],
                layer_cache["video_latent_v"], attention_mask)
        use_checkpoint = self.mot_checkpoint_mixed_attn or any(
            bool(getattr(self.mixtures[name], "use_gradient_checkpointing", False))
            for name in ("video", "latent"))
        if self.training and use_checkpoint:
            return torch.utils.checkpoint.checkpoint(
                module.forward_with_kv, *args, use_reentrant=False)
        return module.forward_with_kv(*args)

    @staticmethod
    def _apply_video_spatial_residual(
        layer_idx: int, video: torch.Tensor,
        residuals: Optional[Dict[int, torch.Tensor]],
        keep: Optional[torch.Tensor], clean_prefix_len: int = 0,
    ) -> torch.Tensor:
        """Write spatial control only to future rows, after every output bias.

        Residuals are already projected to the video's hidden width. Their
        temporal/spatial construction belongs to the geometry adapter. Applying
        the package/motion keep mask here is essential: latent KV dropout alone
        does not remove motion information from the latent residual stream.
        """
        if not residuals or layer_idx not in residuals:
            return video
        residual = residuals[layer_idx]
        if residual.shape != video.shape:
            raise ValueError("video_spatial_residual shape must match video tokens")
        if not 0 <= clean_prefix_len <= video.shape[1]:
            raise ValueError("Invalid video clean prefix length")
        if keep is None or keep.dtype != torch.bool or tuple(keep.shape) != (video.shape[0],):
            raise ValueError("Spatial control requires boolean video_spatial_keep with shape [B]")
        visible = keep.to(device=video.device)[:, None]
        future = torch.arange(video.shape[1], device=video.device)[None] >= clean_prefix_len
        return video + residual.masked_fill(~(visible & future)[..., None], 0)

    @staticmethod
    def _split_modulation(block, t_mod: torch.Tensor):
        if getattr(block, "timestep_free", False):
            # Clean query experts have no time embedding or adaptive modulation.
            zero = t_mod.new_zeros((1, 1, block.self_attn.q.in_features))
            one = torch.ones_like(zero)
            return zero, zero, one, zero, zero, one
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        base_mod = block.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (base_mod + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            # means t_mod has separate modulation for each token, otherwise same modulation for all tokens in the block
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        return shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_mask = attention_mask.to(device=q_cat.device)
        if attn_mask.ndim == 3:
            attn_mask = attn_mask.unsqueeze(1)

        def _forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=attn_mask)

        if self.mot_checkpoint_mixed_attn and self.training:
            return torch.utils.checkpoint.checkpoint(
                _forward,
                q_cat,
                k_cat,
                v_cat,
                use_reentrant=False,
            )
        return _forward(q_cat, k_cat, v_cat)

    @staticmethod
    def _apply_expert_post_block(
        block,
        residual_x: torch.Tensor,
        mixed_attn_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context_payload: Optional[dict],
        context_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))

        if context_payload is not None:
            context = context_payload.get("context")
            if context is not None:
                context_mask = context_payload.get("mask")
                if context_mask is not None and context_mask.dim() == 3:
                    context_mask = context_mask.unsqueeze(1)
                if context_kv is None:
                    x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)
                else:
                    x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask,
                                             context_kv=context_kv)

        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        x = block.gate(x, gate_mlp, block.ffn(mlp_input))
        return x

    def _build_expert_attention_io(
        self,
        expert,
        block,
        x: torch.Tensor,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
    ]:
        """Build per-expert attention tensors and post-block states.

        Args:
            expert: Expert module that owns this `block`; only used to read
                `use_gradient_checkpointing`.
            block: Transformer block for current layer (`expert.blocks[layer_idx]`).
            x: Current expert tokens, shape [B, S, D].
            freqs: RoPE frequencies aligned with token sequence, shape [S, 1, rope_dim].
            t_mod: Time modulation tensor for this expert/layer.

        Returns:
            q: Query after q-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            k: Key after k-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            v: Value after v-proj, shape [B, S, H*Dh].
            residual_x: Original input `x` for residual path in post block.
            gate_msa: Gating tensor for self-attention residual branch.
            shift_mlp: Shift tensor for MLP modulation.
            scale_mlp: Scale tensor for MLP modulation.
            gate_mlp: Gating tensor for MLP residual branch.
            use_gradient_checkpointing: Whether this expert enables checkpointing.
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._split_modulation(block, t_mod)
        attn_input = modulate(block.norm1(x), shift_msa, scale_msa)

        q = block.self_attn.norm_q(block.self_attn.q(attn_input))
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)

        q = rope_apply(q, freqs, block.num_heads)
        k = rope_apply(k, freqs, block.num_heads)

        use_gradient_checkpointing = bool(getattr(expert, "use_gradient_checkpointing", False))
        return (
            q,
            k,
            v,
            x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            use_gradient_checkpointing,
        )

    def _apply_post_with_optional_checkpoint(
        self,
        block,
        residual_x: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        use_gradient_checkpointing: bool,
        mixed_slice: torch.Tensor,
        context_payload: Optional[dict],
        context_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Apply post-attention computations, with optional checkpointing.

        Args:
            block: Transformer block for current layer.
            residual_x: Residual input tokens before attention update, shape [B, S, D].
            gate_msa: Gating tensor used after mixed self-attention.
            shift_mlp: Shift tensor for MLP input modulation.
            scale_mlp: Scale tensor for MLP input modulation.
            gate_mlp: Gating tensor used after MLP.
            use_gradient_checkpointing: If True and training, checkpoint this post block.
            mixed_slice: Mixed-attention output for this expert, shape [B, S, H*Dh].
            context_payload: Optional dict for cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, S, L] or [B, 1, S, L]

        Returns:
            Updated expert tokens after self-attn residual, optional cross-attn, and MLP.
        """
        def _post_fn(
            _mixed_slice: torch.Tensor,
            _x: torch.Tensor,
            _gate_msa: torch.Tensor,
            _shift_mlp: torch.Tensor,
            _scale_mlp: torch.Tensor,
            _gate_mlp: torch.Tensor,
            _context_key: Optional[torch.Tensor],
            _context_value: Optional[torch.Tensor],
            _block=block,
            _context_payload=context_payload,
        ) -> torch.Tensor:
            return self._apply_expert_post_block(
                block=_block,
                residual_x=_x,
                mixed_attn_out=_mixed_slice,
                gate_msa=_gate_msa,
                shift_mlp=_shift_mlp,
                scale_mlp=_scale_mlp,
                gate_mlp=_gate_mlp,
                context_payload=_context_payload,
                context_kv=None if _context_key is None else (_context_key, _context_value),
            )

        context_key, context_value = (None, None) if context_kv is None else context_kv
        if use_gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                _post_fn,
                mixed_slice,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                context_key,
                context_value,
                use_reentrant=False,
            )
        return _post_fn(
            mixed_slice,
            residual_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            context_key,
            context_value,
        )

    def _build_segmented_attention_io(self, block, x, freqs, modulation):
        """Native R/G QKV with compact modulation; never expand all six gates."""
        if (modulation.values.ndim != 4 or modulation.values.shape[2] != 6
                or modulation.values.shape[1] != len(modulation.lengths)
                or any(length <= 0 for length in modulation.lengths)
                or sum(modulation.lengths) != x.shape[1]):
            raise ValueError("Invalid compact stream time modulation")
        groups = tuple(self._split_modulation(block, value)
                       for value in modulation.values.unbind(1))
        normalized = block.norm1(x)
        attn_input = torch.cat([
            modulate(part, group[0], group[1])
            for part, group in zip(normalized.split(modulation.lengths, dim=1), groups)
        ], dim=1)
        q = rope_apply(block.self_attn.norm_q(block.self_attn.q(attn_input)), freqs, block.num_heads)
        k = rope_apply(block.self_attn.norm_k(block.self_attn.k(attn_input)), freqs, block.num_heads)
        v = block.self_attn.v(attn_input)
        return q, k, v, groups


    @staticmethod
    def _apply_segmented_post_block(block, x, mixed, groups, lengths, context_payload):
        projected = block.self_attn.o(mixed)
        x = torch.cat([
            block.gate(part, group[2], update)
            for part, update, group in zip(x.split(lengths, 1), projected.split(lengths, 1), groups)
        ], dim=1)
        if context_payload is not None and context_payload.get("segments") is not None:
            contexts = context_payload["segments"]
            if len(contexts) != len(lengths):
                raise ValueError("One text context is required per reference/generation segment")
            residuals = []
            for part, payload in zip(block.norm3(x).split(lengths, 1), contexts):
                mask = payload.get("mask")
                if mask is not None and mask.ndim == 3:
                    mask = mask.unsqueeze(1)
                residuals.append(block.cross_attn(part, payload["context"], ctx_mask=mask))
            x = x + torch.cat(residuals, dim=1)
        elif context_payload is not None and context_payload.get("context") is not None:
            mask = context_payload.get("mask")
            if mask is not None and mask.ndim == 3:
                mask = mask.unsqueeze(1)
            x = x + block.cross_attn(block.norm3(x), context_payload["context"], ctx_mask=mask)
        normalized = block.norm2(x)
        mlp_input = torch.cat([
            modulate(part, group[3], group[4])
            for part, group in zip(normalized.split(lengths, 1), groups)
        ], dim=1)
        update = block.ffn(mlp_input)
        return torch.cat([
            block.gate(part, group[5], delta)
            for part, delta, group in zip(x.split(lengths, 1), update.split(lengths, 1), groups)
        ], dim=1)

    def _native_i2v_attention(self, qkv, reference_tokens, prefix_mask, *,
                              history_qkv=None, history_active_indices=None,
                              history_inactive_indices=None, video_ucm=None,
                              reference_key=None, require_fused_generation=False):
        """Exact native [latent, R, G, optional action] block decomposition.

        The native mask builder isolates G from ALL other tokens in both
        directions. G is internally bidirectional; [latent, R, optional action] keeps
        the original per-sample visibility/dropout mask. This is specific to
        that topology, not an approximation for arbitrary attention masks.
        """
        if len(qkv) not in (2, 3):
            raise ValueError("Native I2V attention needs latent/video and optional action QKV")
        latent, video = qkv[:2]
        action = qkv[2] if len(qkv) == 3 else None
        if video_ucm is not None:
            raise ValueError("UCM is not included in this release")
        elif history_qkv is None:
            context = nullcontext()
            if require_fused_generation and video[0].is_cuda:
                # A math fallback for 24,960 G tokens would allocate many
                # GiB of per-head scores. Fail clearly instead of attempting it.
                from torch.nn.attention import SDPBackend, sdpa_kernel
                context = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
            with context:
                generation = flash_attention(
                    *(value[:, reference_tokens:] for value in video),
                    num_heads=self.num_heads)
        else:
            # Read-only past is present only for active samples. Keep both
            # subsets as unmasked rectangular FlashAttention calls, avoiding
            # a large [B,G,H+G] materialized mask and H FFNs for inactive rows.
            active, inactive = history_active_indices, history_inactive_indices
            g = tuple(value[:, reference_tokens:] for value in video)
            generation = torch.zeros_like(g[0])
            if len(inactive):
                plain = flash_attention(*(value.index_select(0, inactive) for value in g),
                                        num_heads=self.num_heads)
                generation = generation.index_copy(0, inactive, plain)
            guided = flash_attention(g[0].index_select(0, active),
                torch.cat((g[1].index_select(0, active), history_qkv[1]), dim=1),
                torch.cat((g[2].index_select(0, active), history_qkv[2]), dim=1),
                num_heads=self.num_heads)
            generation = generation.index_copy(0, active, guided)
        prefix_parts = (latent, tuple(value[:, :reference_tokens] for value in video))
        if action is not None:
            prefix_parts += (action,)
        prefix = flash_attention(
            *(torch.cat([part[i] for part in prefix_parts], dim=1) for i in range(3)),
            num_heads=self.num_heads, ctx_mask=prefix_mask)
        parts = prefix.split(tuple(part[0].shape[1] for part in prefix_parts), dim=1)
        output = (parts[0], torch.cat((parts[1], generation), dim=1))
        return output if action is None else output + (parts[2],)

    def _native_i2v_layer(self, layer_idx, tokens, prefix_mask, freqs_all,
                         context_all, t_mod_all, video_latent_attention_mask,
                         video_history=None, video_ucm=None, cross_reference=None,
                         require_fused_generation=False):
        """One complete MoT layer, with no nested checkpoint calls.

        All large QKV, modulation, norm/RoPE intermediates, attention output,
        expert post blocks and sparse CA live inside the same recompute region.
        """
        qkv, cached, reference_key = [], {}, None
        for name, x in zip(self.expert_order, tokens):
            expert, t_mod = self.mixtures[name], t_mod_all[name]
            block = expert.blocks[layer_idx]
            if isinstance(t_mod, SegmentedTimeModulation):
                if video_ucm is not None:
                    raise ValueError("UCM is not included in this release")
                else:
                    q, k, v, groups = self._build_segmented_attention_io(block, x, freqs_all[name], t_mod)
                cached[name] = (groups, t_mod.lengths)
            else:
                values = self._build_expert_attention_io(expert, block, x, freqs_all[name], t_mod)
                q, k, v = values[:3]
                cached[name] = values[4:8]
                del values
            qkv.append((q, k, v))
            del q, k, v
        reference_tokens = t_mod_all["video"].lengths[0]
        history_qkv, history_cached = None, None
        if video_history is not None:
            values = self._build_expert_attention_io(self.mixtures["video"],
                self.mixtures["video"].blocks[layer_idx], tokens[-1],
                video_history["freqs"], video_history["t_mod"])
            history_qkv, history_cached = values[:3], values[4:8]
            del values
        mixed = self._native_i2v_attention(qkv, reference_tokens, prefix_mask,
            history_qkv=history_qkv,
            history_active_indices=None if video_history is None else video_history["active_indices"],
            history_inactive_indices=None if video_history is None else video_history["inactive_indices"],
            video_ucm=video_ucm, reference_key=reference_key,
            require_fused_generation=require_fused_generation)
        history_attention = None if history_qkv is None else flash_attention(
            *history_qkv, num_heads=self.num_heads)
        cross_reference_kv = None
        if cross_reference is not None:
            indices = cross_reference["target_indices"]
            # Only this layer's clean R keys/values are shared. Indexing stays
            # differentiable, including repeated targets; no cache survives
            # the complete-layer checkpoint boundary.
            cross_reference_kv = tuple(
                value[:, :reference_tokens].index_select(0, indices)
                for value in qkv[1][1:])
        # During checkpoint's first forward these large per-expert tensors no
        # longer need to overlap the post-block FFNs / sparse CA in memory.
        del qkv
        del history_qkv
        del reference_key
        updated = {}
        for name, x, attention in zip(self.expert_order, tokens, mixed):
            block = self.mixtures[name].blocks[layer_idx]
            if isinstance(t_mod_all[name], SegmentedTimeModulation):
                groups, stream_lengths = cached[name]
                updated[name] = self._apply_segmented_post_block(
                    block, x, attention, groups, stream_lengths, context_all.get(name))
            else:
                gate, shift, scale, mlp_gate = cached[name]
                updated[name] = self._apply_expert_post_block(
                    block, x, attention, gate, shift, scale, mlp_gate, context_all.get(name))
        key = str(layer_idx)
        if key in self.video_latent_cross_attention:
            updated["video"] = self.video_latent_cross_attention[key](
                updated["video"], updated["latent"], freqs_all["video"], freqs_all["latent"],
                video_latent_attention_mask, query_start=2 * reference_tokens)
        result = tuple(updated[name] for name in self.expert_order)
        if cross_reference is not None:
            result += self._cross_reference_layer(
                layer_idx, tokens[3:], cross_reference_kv, cross_reference)
        if video_history is not None:
            gate, shift, scale, mlp_gate = history_cached
            history = self._apply_expert_post_block(self.mixtures["video"].blocks[layer_idx],
                tokens[-1], history_attention, gate, shift, scale, mlp_gate,
                {"context": video_history["context"], "mask": video_history["context_mask"]})
            result += (history,)
        return result

    def _cross_reference_layer(self, layer_idx, tokens, reference_kv, payload):
        """Update only cross latent/action queries using the self layer's R."""
        names = ("latent", "action")
        qkv, states = [], []
        for name, value in zip(names, tokens):
            expert = self.mixtures[name]
            state = self._build_expert_attention_io(
                expert, expert.blocks[layer_idx], value,
                payload["freqs_all"][name], payload["t_mod_all"][name])
            qkv.append(state[:3])
            states.append(state[4:8])
        mixed = flash_attention(
            torch.cat((qkv[0][0], qkv[1][0]), dim=1),
            torch.cat((qkv[0][1], reference_kv[0], qkv[1][1]), dim=1),
            torch.cat((qkv[0][2], reference_kv[1], qkv[1][2]), dim=1),
            num_heads=self.num_heads, ctx_mask=payload["attention_mask"])
        del qkv
        outputs = []
        for name, value, attention, state in zip(
                names, tokens, mixed.split([value.shape[1] for value in tokens], dim=1), states):
            gate, shift, scale, mlp_gate = state
            outputs.append(self._apply_expert_post_block(
                self.mixtures[name].blocks[layer_idx], value, attention,
                gate, shift, scale, mlp_gate, payload["context_all"][name]))
        return tuple(outputs)

    def _validate_cross_reference(self, payload, embeds_all, prefix_mask, reference_tokens):
        required = {"embeds_all", "freqs_all", "t_mod_all", "context_all",
                    "target_indices", "attention_mask"}
        if not isinstance(payload, dict) or set(payload) != required:
            raise ValueError("cross_reference requires embeds/freqs/t_mod/context_all, target_indices and attention_mask")
        names = {"latent", "action"}
        for key in ("embeds_all", "freqs_all", "t_mod_all", "context_all"):
            if not isinstance(payload[key], dict) or set(payload[key]) != names:
                raise ValueError(f"cross_reference.{key} must contain only latent and action")
        indices = payload["target_indices"]
        video = embeds_all["video"]
        if (not isinstance(indices, torch.Tensor) or indices.ndim != 1
                or indices.dtype != torch.long or not len(indices)
                or indices.device != video.device
                or ((indices < 0) | (indices >= len(video))).any()):
            raise ValueError("cross_reference.target_indices must be nonempty on-device int64 self-batch indices")
        for name in names:
            value = payload["embeds_all"][name]
            if (not isinstance(value, torch.Tensor) or value.ndim != 3
                    or value.shape[0] != len(indices) or value.shape[1] <= 0
                    or value.shape[2] != embeds_all[name].shape[2]
                    or value.device != video.device or value.dtype != embeds_all[name].dtype):
                raise ValueError(f"cross_reference.{name} tokens have incompatible shape/device/dtype")
            if not isinstance(payload["t_mod_all"][name], torch.Tensor):
                raise ValueError("cross_reference sequence modulation must be a tensor")
        query_length = sum(payload["embeds_all"][name].shape[1] for name in names)
        mask = payload["attention_mask"]
        expected = (len(indices), query_length, query_length + reference_tokens)
        if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
                or mask.device != video.device or tuple(mask.shape) != expected
                or not mask.any(-1).all()):
            raise ValueError(f"cross_reference.attention_mask must be a nonempty-row boolean mask {expected}")
        # Sharing is valid only for an action/latent-independent clean stream.
        start = embeds_all["latent"].shape[1]
        reference_rows = prefix_mask[..., start:start + reference_tokens, :]
        if (prefix_mask.dtype != torch.bool or reference_rows[..., :start].any()
                or reference_rows[..., start + reference_tokens:].any()):
            raise ValueError("cross_reference requires self R queries to read only R keys")
        return dict(payload, attention_mask=mask.unsqueeze(1))

    def _forward_native_i2v(self, embeds_all, attention_mask, freqs_all, context_all,
                           t_mod_all, video_latent_attention_mask, requested_layers,
                           return_hidden_layers, video_history=None, video_ucm=None,
                           native_prefix_attention_mask=None, cross_reference=None):
        if self.expert_order not in (["latent", "video"], ["latent", "video", "action"]):
            raise ValueError("Native I2V attention requires latent/video[/action] expert order")
        nr, ng = t_mod_all["video"].lengths
        nl, nv = (embeds_all[name].shape[1] for name in ("latent", "video"))
        na = embeds_all["action"].shape[1] if "action" in self.mixtures else 0
        if nr <= 0 or ng < nr or nv != nr + ng:
            raise ValueError("Native I2V requires a reference frame and matching generation grid")
        if cross_reference is not None and "action" not in self.mixtures:
            raise ValueError("cross_reference requires the three-expert action topology")
        if cross_reference is not None and (
                video_history is not None or video_ucm is not None or return_hidden_layers is not None):
            raise ValueError("cross_reference does not support history, UCM or hidden-layer collection")
        if video_ucm is not None:
            raise ValueError("UCM is not included in this release")
        # Build the smaller mask once per forward, not once per layer/replay.
        # No CUDA scalar extraction: the fixed block isolation is guaranteed
        # by build_wan21_disentangled_mask; dropout only changes latent columns.
        if native_prefix_attention_mask is not None:
            if attention_mask is not None or video_history is not None:
                raise ValueError("Compact native prefix mask requires isolated generation or UCM, no history or full mask")
            self._validate_square_mask(native_prefix_attention_mask,
                embeds_all["video"].shape[0], nl + nr + na)
            prefix_mask = native_prefix_attention_mask
        else:
            self._validate_square_mask(attention_mask, embeds_all["video"].shape[0], nl + nv + na)
            prefix_indices = torch.cat((
                torch.arange(nl + nr, device=attention_mask.device),
                torch.arange(nl + nv, nl + nv + na, device=attention_mask.device)))
            prefix_mask = attention_mask.index_select(-2, prefix_indices).index_select(-1, prefix_indices)
        if prefix_mask.ndim == 3:
            prefix_mask = prefix_mask.unsqueeze(1)
        if cross_reference is not None:
            cross_reference = self._validate_cross_reference(
                cross_reference, embeds_all, prefix_mask, nr)
        use_checkpoint = self.training and torch.is_grad_enabled() and (
            self.mot_checkpoint_mixed_attn or any(
                bool(getattr(expert, "use_gradient_checkpointing", False))
                for expert in self.mixtures.values()))
        tokens = tuple(embeds_all[name] for name in self.expert_order)
        if cross_reference is not None:
            tokens += tuple(cross_reference["embeds_all"][name] for name in ("latent", "action"))
        if video_history is not None:
            video_history = dict(video_history)
            indices = video_history["active_indices"]
            history = video_history["tokens"]
            if (indices.ndim != 1 or indices.dtype != torch.long or len(indices) == 0
                    or history.ndim != 3 or len(history) != len(indices)
                    or history.shape[-1] != embeds_all["video"].shape[-1]):
                raise ValueError("Native history requires nonempty active indices and matching video tokens")
            inactive = torch.ones(len(embeds_all["video"]), device=indices.device, dtype=torch.bool)
            inactive.index_fill_(0, indices, False)
            video_history["inactive_indices"] = inactive.nonzero(as_tuple=False).flatten()
            tokens += (history,)
        hidden = {} if return_hidden_layers is not None else None
        for layer_idx in range(self.num_layers):
            # Bind the layer index at creation: backward replay happens after
            # this Python loop has advanced to the final layer.
            def layer(*inputs, _layer_idx=layer_idx):
                return self._native_i2v_layer(
                    _layer_idx, inputs, prefix_mask, freqs_all, context_all,
                    t_mod_all, video_latent_attention_mask, video_history, video_ucm,
                    cross_reference, native_prefix_attention_mask is not None and video_ucm is None)
            if use_checkpoint:
                tokens = torch.utils.checkpoint.checkpoint(layer, *tokens, use_reentrant=False)
            else:
                tokens = layer(*tokens)
            if layer_idx in requested_layers:
                hidden[layer_idx] = dict(zip(self.expert_order, tokens))
        output = dict(zip(self.expert_order, tokens))
        if cross_reference is not None:
            output.update(zip(("cross_latent", "cross_action"), tokens[3:]))
        return (output, hidden) if hidden is not None else output

    @staticmethod
    def _context_version(context: torch.Tensor):
        # Inference-mode tensors have no version counter. Context identity still
        # prevents reuse with freshly embedded language/proprio on a later call.
        try:
            return context._version
        except RuntimeError:
            return None

    def forward_reference_only(self, *, embeds_all, attention_mask, freqs_all,
                               context_all, t_mod_all):
        """Differentiable latent/R[/action] prefix, without a generation stream.

        R contains exactly the clean first-frame tokens. Unlike the inference
        cache APIs, this path supports native I2V image/text cross-attention and
        retains the entire graph. One non-reentrant checkpoint per complete
        layer bounds the QKV/FFN activation lifetime. There is no video head,
        sparse latent-to-video CA, future video, or persistent module cache.
        """
        if self.expert_order not in (["latent", "video"], ["latent", "video", "action"]):
            raise ValueError("Reference-only execution requires latent/video[/action] expert order")
        for payload in (embeds_all, freqs_all, t_mod_all):
            if set(payload) != set(self.expert_order):
                raise ValueError("Reference-only execution requires exactly the configured prefix experts")
        if isinstance(t_mod_all["video"], SegmentedTimeModulation):
            raise ValueError("Reference-only video must not include an R/G generation stream")
        lengths = tuple(embeds_all[name].shape[1] for name in self.expert_order)
        self._validate_square_mask(attention_mask, len(embeds_all["video"]), sum(lengths))
        mask = attention_mask.unsqueeze(1) if attention_mask.ndim == 3 else attention_mask
        use_checkpoint = self.training and torch.is_grad_enabled() and (
            self.mot_checkpoint_mixed_attn or any(
                bool(getattr(expert, "use_gradient_checkpointing", False))
                for expert in self.mixtures.values()))
        tokens = tuple(embeds_all[name] for name in self.expert_order)
        for layer_idx in range(self.num_layers):
            def layer(*inputs, _layer_idx=layer_idx):
                qkv, states = [], []
                for name, value in zip(self.expert_order, inputs):
                    expert = self.mixtures[name]
                    state = self._build_expert_attention_io(
                        expert, expert.blocks[_layer_idx], value,
                        freqs_all[name], t_mod_all[name])
                    qkv.append(state[:3])
                    states.append(state[4:8])
                mixed = flash_attention(
                    *(torch.cat([entry[i] for entry in qkv], dim=1) for i in range(3)),
                    num_heads=self.num_heads, ctx_mask=mask)
                del qkv
                outputs = []
                for name, value, attention, state in zip(
                        self.expert_order, inputs, mixed.split(lengths, dim=1), states):
                    gate, shift, scale, mlp_gate = state
                    outputs.append(self._apply_expert_post_block(
                        self.mixtures[name].blocks[_layer_idx], value, attention,
                        gate, shift, scale, mlp_gate, context_all.get(name)))
                return tuple(outputs)
            if use_checkpoint:
                tokens = torch.utils.checkpoint.checkpoint(layer, *tokens, use_reentrant=False)
            else:
                tokens = layer(*tokens)
        return dict(zip(self.expert_order, tokens))

    def _cached_video_context(self, layer_cache: dict, context_payload: Optional[dict]):
        context = None if context_payload is None else context_payload.get("context")
        if (context is not None and layer_cache.get("video_context_source") is context
                and layer_cache.get("video_context_version") == self._context_version(context)):
            return layer_cache["video_context_k"], layer_cache["video_context_v"]
        return None

    def prefill_video_cache(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        video_attention_mask: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        """Prefill video branch once and cache per-layer K/V for action denoising.

        Args:
            video_tokens: Video tokens before layer 0, shape [B, Sv, D].
            video_freqs: Video RoPE frequencies, shape [Sv, 1, rope_dim].
            video_t_mod: Video time modulation tensor.
            video_context_payload: Optional dict for video cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sv, L] or [B, 1, Sv, L]
            video_attention_mask: Video self-attention mask, shape [Sv, Sv].

        Returns:
            Layer-wise cache list with length `num_layers`.
            Each entry contains:
                - `k`: video key tensor [B, Sv, H*Dh]
                - `v`: video value tensor [B, Sv, H*Dh]
        """
        self._reject_sparse_cross_attention_cache()
        if "video" not in self.mixtures:
            raise ValueError("MoT requires `video` expert for `prefill_video_cache`.")
        if video_attention_mask.ndim != 2:
            raise ValueError(
                f"`video_attention_mask` must be 2D [S,S], got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_attention_mask.shape[1]:
            raise ValueError(
                f"`video_attention_mask` must be square, got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_tokens.shape[1]:
            raise ValueError(
                "`video_attention_mask` seq length mismatch: "
                f"mask={video_attention_mask.shape[0]} vs tokens={video_tokens.shape[1]}"
            )

        expert = self.mixtures["video"]
        x = video_tokens
        kv_cache: list[dict[str, torch.Tensor]] = []
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            # Build video Q/K/V from current layer input tokens.
            (
                q,
                k,
                v,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=video_freqs,
                t_mod=video_t_mod,
            )
            # Video prefill uses only video self-attention mask.
            mixed = self._mixed_attention(
                q_cat=q,
                k_cat=k,
                v_cat=v,
                attention_mask=video_attention_mask,
            )
            # Update video tokens for the next layer and persist current layer K/V.
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=video_context_payload,
            )
            kv_cache.append({"k": k, "v": v})
        return kv_cache

    def prefill_prefix_cache(
        self,
        *,
        expert_order: Sequence[str],
        embeds_all: Dict[str, torch.Tensor],
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        return_hidden_layers: Optional[Sequence[int]] = None,
        stop_after_layer: Optional[int] = None,
        cache_kv: bool = True,
        geometry_cache: bool = False,
        cache_video_context: bool = False,
    ):
        """Prefill an action-independent expert prefix and cache per-layer K/V.

        This is the latent-aware counterpart of :meth:`prefill_video_cache`.
        It is exact when the selected prefix experts cannot attend to action
        tokens, as is guaranteed by MoBridge's latent/video/action mask. The final
        prefix tokens are returned so callers can also expose the predicted
        world latent without running the prefix a second time.

        Optional hidden-layer indices and ``stop_after_layer`` are zero-based.
        Requesting hidden layers adds a third return value. ``cache_kv=False``
        avoids retaining unused keys/values for a truncated alignment target.

        ``geometry_cache=True`` explicitly enables the clean-first-frame plus
        latent prefix with sparse CA. Its video tokens must contain *only* the
        clean prefix. At each sparse CA layer the cache additionally retains
        ``video_latent_k/v`` projected from that layer's latent block outputs.
        No sparse CA or spatial control is written into the clean prefix.

        ``cache_video_context`` additionally shares each video block's text /
        proprio projection with its suffix. This opt-in execution cache keeps
        gradients, including through checkpoint replay, and adds no weights.
        Its tensors live only in this returned prefix, never on the module.
        Reuse requires the identical, unmodified context tensor; a new context
        safely falls back to projection. Masks remain query-specific.
        """
        self._reject_native_i2v_cache()
        if cache_video_context and (not geometry_cache or not cache_kv):
            raise ValueError("Video context caching requires a retained geometry prefix cache")
        if not geometry_cache:
            self._reject_sparse_cross_attention_cache()
        names = [str(name) for name in expert_order]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"`expert_order` must contain unique prefix experts, got {names}")
        missing_mixtures = [name for name in names if name not in self.mixtures]
        if missing_mixtures:
            raise ValueError(f"MoT prefix experts are unavailable: {missing_mixtures}")
        if geometry_cache and set(names) != {"video", "latent"}:
            raise ValueError("Geometry prefix must contain latent and clean-first-frame video")
        for payload_name, payload in (
            ("embeds_all", embeds_all),
            ("freqs_all", freqs_all),
            ("t_mod_all", t_mod_all),
        ):
            missing = [name for name in names if name not in payload]
            if missing:
                raise ValueError(f"`{payload_name}` is missing prefix experts: {missing}")

        prefix_seq_len = sum(int(embeds_all[name].shape[1]) for name in names)
        self._validate_square_mask(attention_mask, embeds_all[names[0]].shape[0], prefix_seq_len)
        if geometry_cache:
            offsets = {}
            offset = 0
            for name in names:
                offsets[name] = slice(offset, offset + embeds_all[name].shape[1])
                offset += embeds_all[name].shape[1]
            # The cached video is a clean prefix, never a latent-conditioned
            # future stream. Otherwise U/camera could leak back through it.
            if attention_mask[..., offsets["video"], offsets["latent"]].any():
                raise ValueError("Geometry clean video prefix cannot read latent tokens")

        tokens_all = {name: embeds_all[name] for name in names}
        kv_cache: list[dict[str, torch.Tensor]] = []
        last_layer = self.num_layers - 1 if stop_after_layer is None else int(stop_after_layer)
        requested_layers = set(return_hidden_layers or ())
        if not 0 <= last_layer < self.num_layers:
            raise ValueError("stop_after_layer must index an existing MoT layer")
        if any(layer < 0 or layer > last_layer for layer in requested_layers):
            raise ValueError("Requested prefix hidden layer lies outside the executed prefix")
        hidden_layers = {}
        for layer_idx in range(last_layer + 1):
            q_chunks = []
            k_chunks = []
            v_chunks = []
            cached = {}
            seq_lens = []
            for name in names:
                expert = self.mixtures[name]
                block = expert.blocks[layer_idx]
                (
                    q,
                    k,
                    v,
                    residual_x,
                    gate_msa,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                    use_gradient_checkpointing,
                ) = self._build_expert_attention_io(
                    expert=expert,
                    block=block,
                    x=tokens_all[name],
                    freqs=freqs_all[name],
                    t_mod=t_mod_all[name],
                )
                q_chunks.append(q)
                k_chunks.append(k)
                v_chunks.append(v)
                seq_lens.append(int(tokens_all[name].shape[1]))
                cached[name] = {
                    "block": block,
                    "residual_x": residual_x,
                    "gate_msa": gate_msa,
                    "shift_mlp": shift_mlp,
                    "scale_mlp": scale_mlp,
                    "gate_mlp": gate_mlp,
                    "use_gradient_checkpointing": use_gradient_checkpointing,
                }

            q_cat = torch.cat(q_chunks, dim=1)
            k_cat = torch.cat(k_chunks, dim=1)
            v_cat = torch.cat(v_chunks, dim=1)
            mixed = self._mixed_attention(
                q_cat=q_cat,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=attention_mask,
            )
            if cache_kv:
                kv_cache.append({"k": k_cat, "v": v_cat})

            start = 0
            for name, seq_len in zip(names, seq_lens):
                end = start + seq_len
                state = cached[name]
                context_payload = context_all.get(name)
                context_kv = None
                if cache_video_context and name == "video" and context_payload is not None:
                    context = context_payload.get("context")
                    if context is not None:
                        project_context = state["block"].cross_attn.project_context
                        if state["use_gradient_checkpointing"] and self.training:
                            context_kv = torch.utils.checkpoint.checkpoint(
                                project_context, context, use_reentrant=False)
                        else:
                            context_kv = project_context(context)
                        kv_cache[-1].update(video_context_k=context_kv[0], video_context_v=context_kv[1],
                            video_context_source=context, video_context_version=self._context_version(context))
                tokens_all[name] = self._apply_post_with_optional_checkpoint(
                    block=state["block"],
                    residual_x=state["residual_x"],
                    gate_msa=state["gate_msa"],
                    shift_mlp=state["shift_mlp"],
                    scale_mlp=state["scale_mlp"],
                    gate_mlp=state["gate_mlp"],
                    use_gradient_checkpointing=state["use_gradient_checkpointing"],
                    mixed_slice=mixed[:, start:end, :],
                    context_payload=context_payload,
                    context_kv=context_kv,
                )
                start = end
            if geometry_cache and cache_kv and str(layer_idx) in self.video_latent_cross_attention:
                ca = self.video_latent_cross_attention[str(layer_idx)]
                ca_key, ca_value = ca.project_latent(tokens_all["latent"], freqs_all["latent"])
                kv_cache[-1].update(video_latent_k=ca_key, video_latent_v=ca_value)
            if layer_idx in requested_layers:
                hidden_layers[layer_idx] = dict(tokens_all)
        if return_hidden_layers is not None:
            return kv_cache, tokens_all, hidden_layers
        return kv_cache, tokens_all

    def forward_action_with_video_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
    ) -> torch.Tensor:
        """Run action branch with cached video K/V instead of recomputing video tokens.

        Args:
            action_tokens: Action tokens before layer 0, shape [B, Sa, D].
            action_freqs: Action RoPE frequencies, shape [Sa, 1, rope_dim].
            action_t_mod: Action time modulation tensor.
            action_context_payload: Optional dict for action cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sa, L] or [B, 1, Sa, L]
            video_kv_cache: Layer-wise cached video K/V from `prefill_video_cache`.
            attention_mask: Joint [video+action] mask, shape [Sv+Sa, Sv+Sa].
            video_seq_len: Video token count `Sv` in the joint sequence prefix.

        Returns:
            Updated action tokens after all layers, shape [B, Sa, D].
        """
        return self.forward_expert_with_prefix_cache(
            expert_name="action",
            sequence_tokens=action_tokens,
            sequence_freqs=action_freqs,
            sequence_t_mod=action_t_mod,
            sequence_context_payload=action_context_payload,
            prefix_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            prefix_seq_len=video_seq_len,
        )

    def forward_expert_with_prefix_cache(
        self,
        *,
        expert_name: str,
        sequence_tokens: torch.Tensor,
        sequence_freqs: torch.Tensor,
        sequence_t_mod: torch.Tensor,
        sequence_context_payload: Optional[dict],
        prefix_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        prefix_seq_len: int,
        geometry_cache: bool = False,
        video_latent_attention_mask: Optional[torch.Tensor] = None,
        video_spatial_residuals: Optional[Dict[int, torch.Tensor]] = None,
        video_spatial_keep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run one sequence expert against a layer-wise K/V prefix.

        Prefix tensors retain their computation graph when built in training.
        Geometry execution uses the joint implementation so sparse camera CA
        and spatial residuals have precisely the same behavior for one expert.
        """

        self._reject_native_i2v_cache()
        if geometry_cache:
            return self.forward_experts_with_prefix_cache(
                expert_order=[expert_name], sequence_tokens={expert_name: sequence_tokens},
                sequence_freqs={expert_name: sequence_freqs},
                sequence_t_mod={expert_name: sequence_t_mod},
                sequence_context_payload={expert_name: sequence_context_payload},
                prefix_kv_cache=prefix_kv_cache, attention_mask=attention_mask,
                prefix_seq_len=prefix_seq_len, geometry_cache=True,
                video_latent_attention_mask=video_latent_attention_mask,
                video_spatial_residuals=video_spatial_residuals,
                video_spatial_keep=video_spatial_keep)[expert_name]

        self._reject_sparse_cross_attention_cache()
        expert_name = str(expert_name)
        if expert_name not in self.mixtures:
            raise ValueError(f"MoT has no {expert_name!r} expert for cached execution.")
        if len(prefix_kv_cache) != self.num_layers:
            raise ValueError(
                f"`prefix_kv_cache` must contain {self.num_layers} layers, got {len(prefix_kv_cache)}."
            )
        sequence_seq_len = int(sequence_tokens.shape[1])
        total_seq_len = int(prefix_seq_len) + sequence_seq_len
        self._validate_square_mask(attention_mask, sequence_tokens.shape[0], total_seq_len)
        # Use the sequence query rows from the joint [prefix+sequence] mask.
        sequence_attention_mask = attention_mask[..., prefix_seq_len:total_seq_len, :total_seq_len]

        expert = self.mixtures[expert_name]
        x = sequence_tokens
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            # Sequence query/key/value are step-dependent and recomputed each step.
            (
                q_action,
                k_action,
                v_action,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=sequence_freqs,
                t_mod=sequence_t_mod,
            )
            layer_cache = prefix_kv_cache[layer_idx]
            if "k" not in layer_cache or "v" not in layer_cache:
                raise ValueError(
                    f"`prefix_kv_cache[{layer_idx}]` must contain `k` and `v`."
                )

            k_prefix = layer_cache["k"]
            v_prefix = layer_cache["v"]
            if k_prefix.shape[1] != prefix_seq_len or v_prefix.shape[1] != prefix_seq_len:
                raise ValueError(
                    f"`prefix_kv_cache[{layer_idx}]` seq len mismatch, expected {prefix_seq_len}."
                )

            # Sequence queries attend to cached prefix K/V plus their current K/V.
            k_cat = torch.cat([k_prefix, k_action], dim=1)
            v_cat = torch.cat([v_prefix, v_action], dim=1)
            mixed = self._mixed_attention(
                q_cat=q_action,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=sequence_attention_mask,
            )
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=sequence_context_payload,
            )
        return x

    def forward_experts_with_prefix_cache(
        self,
        *,
        expert_order: Sequence[str],
        sequence_tokens: Dict[str, torch.Tensor],
        sequence_freqs: Dict[str, torch.Tensor],
        sequence_t_mod: Dict[str, torch.Tensor],
        sequence_context_payload: Dict[str, Optional[dict]],
        prefix_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        prefix_seq_len: int,
        geometry_cache: bool = False,
        video_latent_attention_mask: Optional[torch.Tensor] = None,
        video_spatial_residuals: Optional[Dict[int, torch.Tensor]] = None,
        video_spatial_keep: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run multiple mutually-visible sequence experts against cached K/V."""

        self._reject_native_i2v_cache()
        if not geometry_cache:
            self._reject_sparse_cross_attention_cache()
        names = [str(name) for name in expert_order]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"expert_order must contain unique experts, got {names}")
        missing = [name for name in names if name not in self.mixtures]
        if missing:
            raise ValueError(f"MoT cached joint experts are unavailable: {missing}")
        if geometry_cache and "latent" in names:
            raise ValueError("Geometry suffix must not recompute the cached latent expert")
        if video_spatial_residuals and (not geometry_cache or "video" not in names):
            raise ValueError("Spatial residuals require a geometry-mode video suffix")
        if video_spatial_residuals and any(
                not isinstance(i, int) or not 0 <= i < self.num_layers
                for i in video_spatial_residuals):
            raise ValueError("Spatial residual keys must be zero-based MoT layer indices")
        if geometry_cache and self.video_latent_cross_attention and "video" in names:
            if video_latent_attention_mask is None:
                raise ValueError("Geometry video suffix requires video_latent_attention_mask")
        for payload_name, payload in (
            ("sequence_tokens", sequence_tokens),
            ("sequence_freqs", sequence_freqs),
            ("sequence_t_mod", sequence_t_mod),
        ):
            absent = [name for name in names if name not in payload]
            if absent:
                raise ValueError(f"{payload_name} is missing experts: {absent}")
        if len(prefix_kv_cache) != self.num_layers:
            raise ValueError(
                f"prefix_kv_cache must contain {self.num_layers} layers, got {len(prefix_kv_cache)}"
            )
        seq_lens = [int(sequence_tokens[name].shape[1]) for name in names]
        sequence_total = sum(seq_lens)
        total = int(prefix_seq_len) + sequence_total
        self._validate_square_mask(attention_mask, sequence_tokens[names[0]].shape[0], total)
        if geometry_cache and attention_mask[..., :prefix_seq_len, prefix_seq_len:].any():
            raise ValueError("Geometry prefix must be independent of suffix tokens")
        query_mask = attention_mask[..., int(prefix_seq_len) :, :]
        tokens_all = {name: sequence_tokens[name] for name in names}
        for layer_idx in range(self.num_layers):
            q_chunks = []
            k_chunks = []
            v_chunks = []
            cached = {}
            for name in names:
                expert = self.mixtures[name]
                block = expert.blocks[layer_idx]
                (
                    q,
                    k,
                    v,
                    residual_x,
                    gate_msa,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                    use_gradient_checkpointing,
                ) = self._build_expert_attention_io(
                    expert=expert,
                    block=block,
                    x=tokens_all[name],
                    freqs=sequence_freqs[name],
                    t_mod=sequence_t_mod[name],
                )
                q_chunks.append(q)
                k_chunks.append(k)
                v_chunks.append(v)
                cached[name] = {
                    "block": block,
                    "residual_x": residual_x,
                    "gate_msa": gate_msa,
                    "shift_mlp": shift_mlp,
                    "scale_mlp": scale_mlp,
                    "gate_mlp": gate_mlp,
                    "use_gradient_checkpointing": use_gradient_checkpointing,
                }
            layer_cache = prefix_kv_cache[layer_idx]
            k_prefix, v_prefix = layer_cache.get("k"), layer_cache.get("v")
            if k_prefix is None or v_prefix is None:
                raise ValueError(f"prefix_kv_cache[{layer_idx}] must contain k and v")
            if int(k_prefix.shape[1]) != int(prefix_seq_len) or int(v_prefix.shape[1]) != int(prefix_seq_len):
                raise ValueError(f"prefix_kv_cache[{layer_idx}] seq len mismatch")
            mixed = self._mixed_attention(
                q_cat=torch.cat(q_chunks, dim=1),
                k_cat=torch.cat([k_prefix, *k_chunks], dim=1),
                v_cat=torch.cat([v_prefix, *v_chunks], dim=1),
                attention_mask=query_mask,
            )
            start = 0
            for name, seq_len in zip(names, seq_lens):
                end = start + seq_len
                state = cached[name]
                context_payload = sequence_context_payload.get(name)
                context_kv = (self._cached_video_context(layer_cache, context_payload)
                              if geometry_cache and name == "video" else None)
                tokens_all[name] = self._apply_post_with_optional_checkpoint(
                    block=state["block"],
                    residual_x=state["residual_x"],
                    gate_msa=state["gate_msa"],
                    shift_mlp=state["shift_mlp"],
                    scale_mlp=state["scale_mlp"],
                    gate_mlp=state["gate_mlp"],
                    use_gradient_checkpointing=state["use_gradient_checkpointing"],
                    mixed_slice=mixed[:, start:end, :],
                    context_payload=context_payload,
                    context_kv=context_kv,
                )
                start = end
            if geometry_cache and "video" in names:
                if self.video_latent_cross_attention:
                    tokens_all["video"] = self._apply_cached_video_latent_cross_attention(
                        layer_idx, tokens_all["video"], sequence_freqs["video"],
                        layer_cache, video_latent_attention_mask)
                tokens_all["video"] = self._apply_video_spatial_residual(
                    layer_idx, tokens_all["video"], video_spatial_residuals,
                    video_spatial_keep)
        return tokens_all

    def forward_action_with_prefix_cache(
        self,
        *,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        prefix_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        prefix_seq_len: int,
    ) -> torch.Tensor:
        """Run action against any action-independent cached expert prefix.

        The existing video-cache implementation is prefix-agnostic internally;
        this explicit API avoids describing a ``[latent, video]`` cache as a
        video-only cache while preserving compatibility with older callers.
        """
        return self.forward_action_with_video_cache(
            action_tokens=action_tokens,
            action_freqs=action_freqs,
            action_t_mod=action_t_mod,
            action_context_payload=action_context_payload,
            video_kv_cache=prefix_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=prefix_seq_len,
        )

    def forward(
        self,
        embeds_all: Dict[str, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor | SegmentedTimeModulation],
        return_hidden_layers: Optional[Sequence[int]] = None,
        video_latent_attention_mask: Optional[torch.Tensor] = None,
        video_spatial_residuals: Optional[Dict[int, torch.Tensor]] = None,
        video_spatial_keep: Optional[torch.Tensor] = None,
        video_clean_prefix_len: int = 0,
        video_history: Optional[dict] = None,
        video_ucm: Optional[dict] = None,
        native_prefix_attention_mask: Optional[torch.Tensor] = None,
        cross_reference: Optional[dict] = None,
    ):
        """Run the expert mixture, optionally sharing native R with cross rows.

        ``cross_reference`` contains sequence-only ``embeds_all``, ``freqs_all``,
        ``t_mod_all`` and ``context_all`` dictionaries (latent/action), on-device
        int64 ``target_indices[M]``, and a boolean ``attention_mask[M,L+A,L+R+A]``.
        Its queries are ordered [latent, action], keys [latent, R, action].
        The caller owns ensuring that each cross row needs exactly its target
        self row's R conditioning, including text, state, image and timestep.
        Outputs add ``cross_latent`` and ``cross_action``; R is never recomputed
        or detached. The default path and its output keys remain unchanged.
        """
        missing = [k for k in self.expert_order if k not in embeds_all]
        if missing:
            raise ValueError(f"Missing expert tokens for {missing}")
        missing = [k for k in self.expert_order if k not in freqs_all]
        if missing:
            raise ValueError(f"Missing expert freqs for {missing}")
        missing = [k for k in self.expert_order if k not in t_mod_all]
        if missing:
            raise ValueError(f"Missing expert t_mod for {missing}")

        if self.video_latent_cross_attention:
            if video_latent_attention_mask is None:
                raise ValueError("Enabled video/latent cross-attention requires video_latent_attention_mask")
            VideoLatentCrossAttention.validate_mask(
                video_latent_attention_mask, embeds_all["video"], embeds_all["latent"])
        if video_spatial_residuals:
            if "video" not in embeds_all or not 0 < video_clean_prefix_len < embeds_all["video"].shape[1]:
                raise ValueError("Full spatial-control forward requires a nonempty clean video prefix")
            if any(not isinstance(i, int) or not 0 <= i < self.num_layers
                   for i in video_spatial_residuals):
                raise ValueError("Spatial residual keys must be zero-based MoT layer indices")

        if native_prefix_attention_mask is not None:
            if (attention_mask is not None or video_history is not None
                    or not isinstance(t_mod_all.get("video"), SegmentedTimeModulation)):
                raise ValueError("Compact native prefix mask requires segmented native R/G and no history or full mask")
        elif attention_mask is None:
            raise ValueError("An attention mask is required outside compact native execution")
        elif attention_mask.ndim not in (2, 3):
            raise ValueError(
                "`attention_mask` must be [S,S] or [B,S,S], got "
                f"shape {tuple(attention_mask.shape)}"
            )
        if attention_mask is not None and attention_mask.shape[-2] != attention_mask.shape[-1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")
        if attention_mask is not None and attention_mask.ndim == 3:
            batch_size = next(iter(embeds_all.values())).shape[0]
            if attention_mask.shape[0] != batch_size:
                raise ValueError(
                    f"attention batch mismatch: {attention_mask.shape[0]} vs {batch_size}"
                )

        tokens_all = {k: v for k, v in embeds_all.items()}
        hidden_layers = {} if return_hidden_layers is not None else None
        requested_layers = set(return_hidden_layers or ())
        invalid_layers = sorted(i for i in requested_layers if i < 0 or i >= self.num_layers)
        if invalid_layers:
            raise ValueError(
                f"`return_hidden_layers` contains invalid layer indices {invalid_layers}; "
                f"valid range is [0, {self.num_layers - 1}]."
            )

        if isinstance(t_mod_all.get("video"), SegmentedTimeModulation):
            if not bool(getattr(self.mixtures["video"], "has_image_input", False)):
                raise ValueError("Compact R/G modulation is specific to native I2V")
            if video_spatial_residuals:
                raise ValueError("Native I2V does not support geometry spatial residuals")
            return self._forward_native_i2v(
                embeds_all, attention_mask, freqs_all, context_all, t_mod_all,
                video_latent_attention_mask, requested_layers, return_hidden_layers,
                video_history=video_history, video_ucm=video_ucm,
                native_prefix_attention_mask=native_prefix_attention_mask,
                cross_reference=cross_reference)

        if cross_reference is not None:
            raise ValueError("cross_reference requires native I2V R/G execution")
        if video_history is not None:
            raise ValueError("Short video history is only supported by native I2V execution")
        if video_ucm is not None:
            raise ValueError("UCM is not included in this release")

        for layer_idx in range(self.num_layers):
            q_chunks = []
            k_chunks = []
            v_chunks = []
            cached = {}
            seq_lens = []

            for name in self.expert_order:
                expert = self.mixtures[name]
                block = expert.blocks[layer_idx]
                x = tokens_all[name]
                freqs = freqs_all[name]
                t_mod = t_mod_all[name]

                (
                    q,
                    k,
                    v,
                    residual_x,
                    gate_msa,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                    use_gradient_checkpointing,
                ) = self._build_expert_attention_io(
                    expert=expert,
                    block=block,
                    x=x,
                    freqs=freqs,
                    t_mod=t_mod,
                )

                q_chunks.append(q)
                k_chunks.append(k)
                v_chunks.append(v)
                seq_lens.append(x.shape[1])
                cached[name] = {
                    "block": block,
                    "residual_x": residual_x,
                    "gate_msa": gate_msa,
                    "shift_mlp": shift_mlp,
                    "scale_mlp": scale_mlp,
                    "gate_mlp": gate_mlp,
                    "use_gradient_checkpointing": use_gradient_checkpointing,
                }

            # 3. concat all tokens for mixed attention
            q_cat = torch.cat(q_chunks, dim=1)
            k_cat = torch.cat(k_chunks, dim=1)
            v_cat = torch.cat(v_chunks, dim=1)

            total_seq = q_cat.shape[1]
            if attention_mask.shape[-1] != total_seq:
                raise ValueError(
                    "Attention mask seq length mismatch: "
                    f"mask={attention_mask.shape[-1]} vs tokens={total_seq}"
                )

            mixed = self._mixed_attention(q_cat=q_cat, k_cat=k_cat, v_cat=v_cat, attention_mask=attention_mask)

            start = 0
            for name, seq_len in zip(self.expert_order, seq_lens):
                # 4. split mixed attention output and apply post-attention blocks for each expert
                end = start + seq_len
                mixed_slice = mixed[:, start:end, :]
                cached_expert = cached[name]
                block = cached_expert["block"]
                context_payload = context_all.get(name)

                updated_tokens = self._apply_post_with_optional_checkpoint(
                    block=block,
                    residual_x=cached_expert["residual_x"],
                    gate_msa=cached_expert["gate_msa"],
                    shift_mlp=cached_expert["shift_mlp"],
                    scale_mlp=cached_expert["scale_mlp"],
                    gate_mlp=cached_expert["gate_mlp"],
                    use_gradient_checkpointing=cached_expert["use_gradient_checkpointing"],
                    mixed_slice=mixed_slice,
                    context_payload=context_payload,
                )

                tokens_all[name] = updated_tokens
                start = end

            if self.video_latent_cross_attention:
                self._apply_video_latent_cross_attention(
                    layer_idx, tokens_all, freqs_all, video_latent_attention_mask)
            if video_spatial_residuals:
                tokens_all["video"] = self._apply_video_spatial_residual(
                    layer_idx, tokens_all["video"], video_spatial_residuals,
                    video_spatial_keep, video_clean_prefix_len)

            if layer_idx in requested_layers:
                hidden_layers[layer_idx] = {name: tokens for name, tokens in tokens_all.items()}

        if hidden_layers is not None:
            return tokens_all, hidden_layers
        return tokens_all
