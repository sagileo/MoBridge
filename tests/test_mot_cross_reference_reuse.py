import torch

from test_wan21_disentangled import model_and_batch

from mobridge.models.disentangled_stage1 import build_disentangled_attention_mask

from mobridge.models.wan21_disentangled import build_wan21_disentangled_mask

from mobridge.models.wan22.wan_video_dit import SegmentedTimeModulation

def _fixture(checkpoint=False, targets=(1, 0, 1)):
    model, _ = model_and_batch(checkpoint=checkpoint, aux_hidden_dim=6)
    mot = model.mot
    for block in mot.mixtures["video"].blocks:
        block.cross_attn.enable_grouped_state_attention(text_tokens=2)
    with torch.no_grad():
        for block in mot.mixtures["video"].blocks:
            block.cross_attn.state_gate.fill_(.2)
        for module in mot.video_latent_cross_attention.values():
            module.gate.fill_(.3)
        for name, parameter in mot.named_parameters():
            if "lora_B" in name:
                parameter.normal_(0, .03)
    b, h, nr, ng = 2, 2, 2, 6
    indices = torch.tensor(targets, dtype=torch.long)
    m = len(indices)
    raw = {}

    def leaf(name, *shape):
        raw[name] = torch.randn(*shape).requires_grad_()
        return raw[name]

    def rope(length):
        phase = torch.randn(length, 1, 3)
        return torch.polar(torch.ones_like(phase), phase)

    embeds = {name: leaf("self_" + name, b, length, width)
              for name, length, width in (("latent", 2*h, 6), ("video", nr+ng, 12), ("action", 2*h, 6))}
    freqs = {name: rope(value.shape[1]) for name, value in embeds.items()}
    mods = {name: leaf("self_t_" + name, b, 2*h, 6, 6) for name in ("latent", "action")}
    mods["video"] = SegmentedTimeModulation(leaf("self_t_video", b, 2, 6, 12), (nr, ng))
    contexts = {name: {"context": leaf("self_c_" + name, b, 3, 6),
                       "mask": torch.ones(b, 2*h, 3, dtype=torch.bool)} for name in ("latent", "action")}
    contexts["video"] = {"context": leaf("self_c_video", b, 260, 12),
                         "mask": torch.ones(b, nr+ng, 260, dtype=torch.bool)}
    mask = build_wan21_disentangled_mask(horizon=h, video_seq_len=nr+ng,
        reference_tokens=nr, latent_keep=torch.tensor([True, False]))
    ca_mask = torch.ones(b, nr+ng, 2*h, dtype=torch.bool)
    ca_mask[:, :2*nr] = False
    ca_mask[1] = False
    base = dict(embeds_all=embeds, freqs_all=freqs, t_mod_all=mods, context_all=contexts,
                attention_mask=mask, video_latent_attention_mask=ca_mask)
    cross_square = build_disentangled_attention_mask(horizon=h, sink_tokens=0,
        video_seq_len=nr, video_tokens_per_frame=nr, video_latent_self_attention=False)
    query_rows = torch.cat((torch.arange(2*h), torch.arange(2*h+nr, 4*h+nr)))
    cross = dict(
        embeds_all={name: leaf("cross_" + name, m, 2*h, 6) for name in ("latent", "action")},
        freqs_all={name: rope(2*h) for name in ("latent", "action")},
        t_mod_all={name: leaf("cross_t_" + name, m, 2*h, 6, 6) for name in ("latent", "action")},
        context_all={name: {"context": leaf("cross_c_" + name, m, 3, 6),
                           "mask": torch.ones(m, 2*h, 3, dtype=torch.bool)} for name in ("latent", "action")},
        target_indices=indices,
        attention_mask=cross_square.index_select(0, query_rows).unsqueeze(0).expand(m, -1, -1).clone())
    return mot, base, cross, raw, cross_square

def _loss(output):
    return sum((i + 1) * value.square().mean() for i, value in enumerate(output.values()))
