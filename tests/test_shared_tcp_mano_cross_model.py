import torch

from mobridge.core.shared_tcp_mano import GRIP_DIMS

from mobridge.models.shared_tcp_mano_cross_pair import (
    PROTOCOL, cross_attention_mask, motion_pre_state, partial_action_pair,
    partial_action_pre_state, run_reference_cross_training, validate_reference_cross_config,
)

from test_shared_tcp_mano_model import tiny_model

def fixture(checkpoint=False):
    model, batch = tiny_model(checkpoint=checkpoint, native_preservation=True, stride=1, horizon=12)
    model.cfg.stage1_text_dropout_prob = 1.
    model.cfg.disentangled_stage1["reference_cross_pair"] = dict(
        enabled=True, protocol=PROTOCOL, pair_fraction=.4, action_weight=.25,
        data_contract=dict(fingerprint="tiny_contract"))
    model.shared_tcp_mano_options["sequence_timestep_precision"] = "fp32"
    model.train()
    src, dst = torch.tensor([0, 2]), torch.tensor([2, 0])
    targets = [batch["source"][i] for i in dst]
    valid = torch.zeros(2, 12, 80, dtype=torch.bool)
    valid[:, :, :20] = True
    valid[1, :, GRIP_DIMS] = False
    actions = batch["actions"].index_select(0, src).clone()
    actions[..., 20:] = 0
    actions[1, :, GRIP_DIMS] = 0
    batch["cross_pair"] = dict(source_indices=src, target_indices=dst, target_sources=targets,
        source=targets, actions=actions, action_valid_mask=valid,
        action_confidence=valid.float(), selected=torch.ones(2, dtype=torch.bool),
        action_dim_is_pad=torch.zeros(2, 80, dtype=torch.bool),
        action_is_pad=torch.zeros(2, 12, dtype=torch.bool), protocol_fingerprint="tiny_contract")
    return model, batch
