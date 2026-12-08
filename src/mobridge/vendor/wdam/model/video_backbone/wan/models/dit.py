"""SDPA path used by the bundled Wan vision transformer.

Only the compatibility-mode branch of the OpenWAM/DiffSynth attention helper
is needed for both callers in image_encoder.py. See ../license/.
"""
from einops import rearrange
from torch.nn.functional import scaled_dot_product_attention


def flash_attention(q, k, v, num_heads, compatibility_mode=False, attn_mask=None):
    if not compatibility_mode:
        raise ValueError("The Wan vision encoder uses compatibility-mode SDPA.")
    q, k, v = (rearrange(t, "b s (n d) -> b n s d", n=num_heads) for t in (q, k, v))
    out = scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    return rearrange(out, "b n s d -> b s (n d)")
