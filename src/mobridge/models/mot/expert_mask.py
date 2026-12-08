from __future__ import annotations

import torch


def build_prefix_conditioned_sequence_mask(
    prefix_seq_len: int,
    sequence_seq_len: int,
) -> torch.Tensor:
    """Allow a noisy sequence to read a frozen prefix and itself only.

    Prefix rows cannot read sequence keys. In the cached execution path only
    the bottom query rows are evaluated, but retaining the complete square
    mask makes the information-flow contract directly testable.
    """

    prefix_seq_len = int(prefix_seq_len)
    sequence_seq_len = int(sequence_seq_len)
    if prefix_seq_len <= 0 or sequence_seq_len <= 0:
        raise ValueError(
            "prefix and sequence lengths must be positive, got "
            f"{prefix_seq_len} and {sequence_seq_len}"
        )
    total = prefix_seq_len + sequence_seq_len
    mask = torch.zeros(total, total, dtype=torch.bool)
    mask[:prefix_seq_len, :prefix_seq_len] = True
    mask[prefix_seq_len:, :] = True
    return mask


def build_prefix_conditioned_joint_mask(
    prefix_seq_len: int,
    sequence_seq_lens: list[int] | tuple[int, ...],
) -> torch.Tensor:
    """Allow multiple noisy sequences to read a frozen prefix and each other.

    Prefix rows remain prefix-only. Every sequence query row can read the
    prefix plus all sequence keys, implementing a bidirectional joint flow.
    """

    prefix_seq_len = int(prefix_seq_len)
    sequence_seq_lens = [int(length) for length in sequence_seq_lens]
    if prefix_seq_len <= 0 or not sequence_seq_lens:
        raise ValueError("prefix and at least one sequence are required")
    if any(length <= 0 for length in sequence_seq_lens):
        raise ValueError(f"all sequence lengths must be positive: {sequence_seq_lens}")
    sequence_total = sum(sequence_seq_lens)
    total = prefix_seq_len + sequence_total
    mask = torch.zeros(total, total, dtype=torch.bool)
    mask[:prefix_seq_len, :prefix_seq_len] = True
    mask[prefix_seq_len:, :] = True
    return mask


def build_deployable_world_model_mask(
    seq_lens: dict[str, int],
    *,
    video_to_video_mask: torch.Tensor,
    video_tokens_per_frame: int,
    joint_future_video: bool,
    isolate_sequence_experts: bool = False,
    order: list[str] | None = None,
) -> torch.Tensor:
    """Build the deployable video/world-latent/action visibility mask.

    The deploy video is an ordinary I2V stream and never reads either sequence
    expert.  By default world-latent and action rows read one another
    bidirectionally plus the clean first-frame video prefix.  When
    ``isolate_sequence_experts`` is true, each sequence expert only reads the
    clean first-frame video prefix and itself; this is the fully unconditioned
    cross-expert variant.  In the joint variant non-isolated sequence rows also
    read the current noisy future-video tokens.
    """

    order = order or ["deploy_video", "world_latent", "deploy_action"]
    present = [
        (name, int(seq_lens[name]))
        for name in order
        if name in seq_lens and int(seq_lens[name]) > 0
    ]
    present_names = {name for name, _ in present}
    required = {"deploy_video", "world_latent"}
    allowed = required | {"deploy_action"}
    if not required.issubset(present_names) or not present_names.issubset(allowed):
        raise ValueError(
            "deployable world-model mask requires deploy_video and world_latent, "
            f"with optional deploy_action; got {dict(present)}"
        )
    if int(video_tokens_per_frame) <= 0:
        raise ValueError("video_tokens_per_frame must be positive")

    starts: dict[str, tuple[int, int]] = {}
    offset = 0
    for name, length in present:
        starts[name] = (offset, offset + length)
        offset += length
    mask = torch.zeros(offset, offset, dtype=torch.bool)

    video_start, video_end = starts["deploy_video"]
    expected_video_shape = (video_end - video_start, video_end - video_start)
    if tuple(video_to_video_mask.shape) != expected_video_shape:
        raise ValueError(
            "video_to_video_mask shape mismatch: "
            f"got {tuple(video_to_video_mask.shape)}, expected {expected_video_shape}"
        )
    mask[video_start:video_end, video_start:video_end] = video_to_video_mask.to(
        dtype=torch.bool, device=mask.device
    )

    clean_video_end = min(video_start + int(video_tokens_per_frame), video_end)
    visible_video_end = video_end if bool(joint_future_video) else clean_video_end
    world_start, world_end = starts["world_latent"]
    sequence_ranges = [(world_start, world_end)]
    action_range = starts.get("deploy_action")
    if action_range is not None:
        sequence_ranges.append(action_range)
    for row_start, row_end in sequence_ranges:
        mask[row_start:row_end, video_start:visible_video_end] = True
        mask[row_start:row_end, world_start:world_end] = True
        if action_range is not None:
            action_start, action_end = action_range
            mask[row_start:row_end, action_start:action_end] = True
    if isolate_sequence_experts:
        # Keep the clean first-frame condition, but remove all cross-expert
        # visibility (including world-latent <-> action).  The video expert
        # already cannot read either sequence expert above.
        mask[world_start:world_end, world_start:world_end] = True
        if action_range is not None:
            action_start, action_end = action_range
            mask[world_start:world_end, action_start:action_end] = False
            mask[action_start:action_end, world_start:world_end] = False
        mask[world_start:world_end, video_start + int(video_tokens_per_frame):video_end] = False
        if action_range is not None:
            mask[action_start:action_end, video_start + int(video_tokens_per_frame):video_end] = False
    return mask


def build_world_latent_alignment_joint_mask(
    *,
    video_seq_len: int,
    query_action_seq_len: int,
    video_to_video_mask: torch.Tensor,
) -> torch.Tensor:
    """Build the Robust-WAM-style joint video/query/action allow-mask.

    The action expert owns one combined ``[world queries, noisy actions]``
    sequence.  Those rows read the complete current video stream and one
    another bidirectionally.  Video rows retain the VideoDiT's native I2V mask
    and never read query/action keys, so information flow is strictly
    ``video -> query/action``.
    """

    video_seq_len = int(video_seq_len)
    query_action_seq_len = int(query_action_seq_len)
    if video_seq_len <= 0 or query_action_seq_len <= 0:
        raise ValueError(
            "video and query/action lengths must be positive, got "
            f"{video_seq_len} and {query_action_seq_len}"
        )
    if tuple(video_to_video_mask.shape) != (video_seq_len, video_seq_len):
        raise ValueError(
            "video_to_video_mask shape mismatch: "
            f"got {tuple(video_to_video_mask.shape)}, "
            f"expected {(video_seq_len, video_seq_len)}"
        )
    total = video_seq_len + query_action_seq_len
    mask = torch.zeros(total, total, dtype=torch.bool)
    mask[:video_seq_len, :video_seq_len] = video_to_video_mask.to(
        dtype=torch.bool, device=mask.device
    )
    mask[video_seq_len:, :] = True
    return mask


def build_world_latent_idm_mask(
    *,
    noisy_video_seq_len: int,
    clean_video_seq_len: int,
    latent_seq_len: int,
    action_seq_len: int,
    noisy_video_mask: torch.Tensor | None,
    clean_video_mask: torch.Tensor,
) -> torch.Tensor:
    """Build the sequential video -> world-latent -> action IDM mask.

    Training may include both a noisy video stream (the video FM target) and a
    clean teacher-forcing stream.  Inference omits the noisy stream.  The two
    video streams are isolated, latent-prefix rows read latent only, and action
    rows read clean video, latent prefix, and action itself.
    """

    noisy_len = int(noisy_video_seq_len)
    clean_len = int(clean_video_seq_len)
    latent_len = int(latent_seq_len)
    action_len = int(action_seq_len)
    if noisy_len < 0 or min(clean_len, latent_len, action_len) <= 0:
        raise ValueError(
            "IDM sequence lengths require noisy>=0 and clean/latent/action>0, got "
            f"{noisy_len}, {clean_len}, {latent_len}, {action_len}"
        )
    if tuple(clean_video_mask.shape) != (clean_len, clean_len):
        raise ValueError(
            "clean_video_mask shape mismatch: "
            f"got {tuple(clean_video_mask.shape)}, expected {(clean_len, clean_len)}"
        )
    if noisy_len:
        if noisy_video_mask is None or tuple(noisy_video_mask.shape) != (
            noisy_len,
            noisy_len,
        ):
            raise ValueError(
                "noisy_video_mask shape mismatch: "
                f"got {None if noisy_video_mask is None else tuple(noisy_video_mask.shape)}, "
                f"expected {(noisy_len, noisy_len)}"
            )

    noisy_start, noisy_end = 0, noisy_len
    clean_start, clean_end = noisy_end, noisy_end + clean_len
    latent_start, latent_end = clean_end, clean_end + latent_len
    action_start, action_end = latent_end, latent_end + action_len
    mask = torch.zeros(action_end, action_end, dtype=torch.bool)
    if noisy_len:
        mask[noisy_start:noisy_end, noisy_start:noisy_end] = noisy_video_mask.to(
            dtype=torch.bool, device=mask.device
        )
    mask[clean_start:clean_end, clean_start:clean_end] = clean_video_mask.to(
        dtype=torch.bool, device=mask.device
    )
    mask[latent_start:latent_end, latent_start:latent_end] = True
    mask[action_start:action_end, clean_start:clean_end] = True
    mask[action_start:action_end, latent_start:latent_end] = True
    mask[action_start:action_end, action_start:action_end] = True
    return mask


def build_causal_expert_mask(seq_lens: dict[str, int], order: list[str] | None = None) -> torch.Tensor:
    """Build allow-mask for [latent, video, action] conditioning.

    latent rows see latent only; video rows see latent+video; action rows see all
    present earlier experts plus action.
    """

    order = order or ["latent", "video", "action"]
    present = [(name, int(seq_lens[name])) for name in order if name in seq_lens and int(seq_lens[name]) > 0]
    total = sum(length for _, length in present)
    mask = torch.zeros(total, total, dtype=torch.bool)
    starts: dict[str, tuple[int, int]] = {}
    offset = 0
    for name, length in present:
        starts[name] = (offset, offset + length)
        offset += length
    allowed_prefix: list[str] = []
    for name, _ in present:
        allowed_prefix.append(name)
        row_start, row_end = starts[name]
        visible = [n for n in allowed_prefix if n in starts]
        if name == "latent":
            visible = ["latent"]
        for visible_name in visible:
            col_start, col_end = starts[visible_name]
            mask[row_start:row_end, col_start:col_end] = True
    return mask


def build_latent_conditioned_independent_mask(
    seq_lens: dict[str, int],
    order: list[str] | None = None,
) -> torch.Tensor:
    """Inference mask where video/action see latent but not each other."""

    order = order or ["latent", "video", "action"]
    present = [(name, int(seq_lens[name])) for name in order if name in seq_lens and int(seq_lens[name]) > 0]
    total = sum(length for _, length in present)
    mask = torch.zeros(total, total, dtype=torch.bool)
    starts: dict[str, tuple[int, int]] = {}
    offset = 0
    for name, length in present:
        starts[name] = (offset, offset + length)
        offset += length

    for name, _ in present:
        row_start, row_end = starts[name]
        visible = [name]
        if name in {"video", "action"} and "latent" in starts:
            visible.insert(0, "latent")
        for visible_name in visible:
            col_start, col_end = starts[visible_name]
            mask[row_start:row_end, col_start:col_end] = True
    return mask


def build_latent_video_action_training_mask(
    seq_lens: dict[str, int],
    *,
    video_to_video_mask: torch.Tensor | None = None,
    video_tokens_per_frame: int | None = None,
    action_can_see_latent: bool = True,
    order: list[str] | None = None,
) -> torch.Tensor:
    """MoBridge/FastWAM MoT mask for latent + video + action training/inference.

    Rules:
    - latent rows see latent and first-frame video tokens;
    - first-frame video rows see only first-frame video tokens;
    - future video rows see latent and video according to FastWAM's video mask;
    - action rows see action, first-frame video tokens, and optionally latent tokens;
    - video and action never see each other's future/noisy tokens.
    """

    order = order or ["latent", "video", "action"]
    present = [(name, int(seq_lens[name])) for name in order if name in seq_lens and int(seq_lens[name]) > 0]
    total = sum(length for _, length in present)
    mask = torch.zeros(total, total, dtype=torch.bool)
    starts: dict[str, tuple[int, int]] = {}
    offset = 0
    for name, length in present:
        starts[name] = (offset, offset + length)
        offset += length

    if "latent" in starts:
        row_start, row_end = starts["latent"]
        mask[row_start:row_end, row_start:row_end] = True
        if "video" in starts and video_tokens_per_frame is not None:
            video_start, video_end = starts["video"]
            first_frame_tokens = min(int(video_tokens_per_frame), video_end - video_start)
            if first_frame_tokens > 0:
                mask[row_start:row_end, video_start : video_start + first_frame_tokens] = True

    if "video" in starts:
        row_start, row_end = starts["video"]
        if "latent" in starts:
            col_start, col_end = starts["latent"]
            mask[row_start:row_end, col_start:col_end] = True
        if video_to_video_mask is None:
            raise ValueError("video_to_video_mask is required when video tokens are present")
        video_to_video_mask = video_to_video_mask.to(dtype=torch.bool, device=mask.device)
        expected = (row_end - row_start, row_end - row_start)
        if tuple(video_to_video_mask.shape) != expected:
            raise ValueError(
                f"video_to_video_mask shape mismatch: got {tuple(video_to_video_mask.shape)}, expected {expected}"
            )
        mask[row_start:row_end, row_start:row_end] = video_to_video_mask
        if video_tokens_per_frame is not None:
            first_frame_tokens = min(int(video_tokens_per_frame), row_end - row_start)
            if first_frame_tokens > 0 and "latent" in starts:
                col_start, col_end = starts["latent"]
                mask[row_start : row_start + first_frame_tokens, col_start:col_end] = False

    for sequence_name in ("action", "human_motion"):
        if sequence_name not in starts:
            continue
        row_start, row_end = starts[sequence_name]
        if action_can_see_latent and "latent" in starts:
            col_start, col_end = starts["latent"]
            mask[row_start:row_end, col_start:col_end] = True
        mask[row_start:row_end, row_start:row_end] = True
        if "video" in starts and video_tokens_per_frame is not None:
            video_start, video_end = starts["video"]
            first_frame_tokens = min(int(video_tokens_per_frame), video_end - video_start)
            if first_frame_tokens > 0:
                mask[row_start:row_end, video_start : video_start + first_frame_tokens] = True

    return mask
