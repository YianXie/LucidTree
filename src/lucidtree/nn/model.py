from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from lucidtree.constants import BOARD_SIZE


class PolicyValueModel(nn.Module):
    """
    Base class of every LucidTree network.

    A model maps encoded planes of shape (B, C, 19, 19) to (policy logits of
    shape (B, 362), value of shape (B,) in [-1, 1] for the side to move).

    `feature_set` names the input encoding it expects (see
    :func:`lucidtree.nn.features_v2.encode_for_model`), and :meth:`config`
    returns what :func:`build_model` needs to rebuild it from a checkpoint.
    """

    feature_set: str = "v1"
    # The board size of the training data. Set when a checkpoint is loaded.
    trained_board_size: int = BOARD_SIZE

    def supports_board_size(self, size: int) -> bool:
        """Whether the network can evaluate a board of `size` at all."""
        return size == self.trained_board_size

    def config(self) -> dict[str, Any]:
        return {"arch": "v1"}


class PolicyValueNetwork(PolicyValueModel):
    """
    A small policy-value network for Go (v1: 10 plain conv layers)
    """

    def __init__(
        self,
        in_channels: int = 6,
        board_size: int = BOARD_SIZE,
    ) -> None:
        """
        Initialize the small policy-value network

        Args:
            in_channels (int, optional): the in_channels, or how many 'planes' of data is given. Defaults to 6.
            board_size (int, optional): the board size. Defaults to BOARD_SIZE.
        """
        super().__init__()
        self.action_size = board_size * board_size + 1  # + pass
        self.board_size = board_size

        hidden = 128
        self.trunk = nn.Sequential(
            # 10 convolution layers
            nn.Conv2d(
                in_channels=in_channels, out_channels=hidden, kernel_size=3, padding=1
            ),
            nn.GroupNorm(num_groups=8, num_channels=hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=hidden, out_channels=hidden, kernel_size=3, padding=1
            ),
            nn.GroupNorm(num_groups=8, num_channels=hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=hidden, out_channels=hidden, kernel_size=3, padding=1
            ),
            nn.GroupNorm(num_groups=8, num_channels=hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=hidden, out_channels=hidden, kernel_size=3, padding=1
            ),
            nn.GroupNorm(num_groups=8, num_channels=hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=hidden, out_channels=hidden, kernel_size=3, padding=1
            ),
            nn.GroupNorm(num_groups=8, num_channels=hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=hidden, out_channels=hidden, kernel_size=3, padding=1
            ),
            nn.GroupNorm(num_groups=8, num_channels=hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=hidden, out_channels=hidden, kernel_size=3, padding=1
            ),
            nn.GroupNorm(num_groups=8, num_channels=hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=hidden, out_channels=hidden, kernel_size=3, padding=1
            ),
            nn.GroupNorm(num_groups=8, num_channels=hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=hidden, out_channels=hidden, kernel_size=3, padding=1
            ),
            nn.GroupNorm(num_groups=8, num_channels=hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=hidden, out_channels=hidden, kernel_size=3, padding=1
            ),
            nn.GroupNorm(num_groups=8, num_channels=hidden),
            nn.ReLU(inplace=True),
        )

        # Policy head
        policy_out = 16
        self.policy_head = nn.Sequential(
            nn.Conv2d(hidden, policy_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(policy_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(policy_out, 1, kernel_size=1, bias=True),
        )
        self.policy_pass = nn.Linear(hidden, 1)

        # Value head
        value_out = 8
        self.value_head = nn.Sequential(
            nn.Conv2d(in_channels=hidden, out_channels=value_out, kernel_size=1),
            nn.BatchNorm2d(num_features=value_out),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(
                in_features=value_out * board_size * board_size, out_features=hidden
            ),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(in_features=hidden, out_features=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Make one round of prediction

        Args:
            x (Any): the input data

        Returns:
            tuple[torch.Tensor, torch.Tensor]: the policy logits, followed by the value
        """
        # x: (B, C, BOARD_SIZE, BOARD_SIZE)
        h = self.trunk(x)

        # Policy logits
        p_map = self.policy_head(h)  # (B, 1, 19, 19)
        p_board = p_map.flatten(1)  # (B, 361)

        # pass logit (simple global average pooling)
        pooled = h.mean(dim=(2, 3))  # (B, hidden)
        p_pass = self.policy_pass(pooled)  # (B, 1)

        policy_logits = torch.cat([p_board, p_pass], dim=1)  # (B, 362)

        # Value
        value = self.value_head(h).squeeze(1)  # (B,)

        return policy_logits, value


class GlobalPoolingBias(nn.Module):
    """
    KataGo-style global pooling: summarise the whole board (mean and max of a
    few channels) and add the result to every point as a per-channel bias.
    Lets local features react to global facts such as who is ahead or how
    many ko threats exist, which a stack of 3x3 convolutions sees only slowly.
    """

    def __init__(self, channels: int, pooled: int = 32) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, pooled, kernel_size=1, bias=False)
        self.norm = nn.BatchNorm2d(pooled)
        self.linear = nn.Linear(2 * pooled, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = torch.relu(self.norm(self.conv(x)))
        pooled = torch.cat([g.mean(dim=(2, 3)), g.amax(dim=(2, 3))], dim=1)
        return x + self.linear(pooled)[:, :, None, None]


class ResidualBlock(nn.Module):
    """conv-BN-ReLU-conv-BN with a skip connection, optionally global pooling."""

    def __init__(self, channels: int, global_pooling: bool = False) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.gpool = GlobalPoolingBias(channels) if global_pooling else None
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.norm1(self.conv1(x)))
        if self.gpool is not None:
            h = self.gpool(h)
        h = self.norm2(self.conv2(h))
        return torch.relu(x + h)


class ResNetPolicyValueNetwork(PolicyValueModel):
    """
    The v2 network: a residual trunk with global pooling, on the v2 planes.

    - stem: 3x3 conv to `channels`
    - trunk: `blocks` residual blocks; every `gpool_every`-th one also has a
      global pooling bias
    - policy head: 1x1 conv + global pooling bias, then a 1x1 conv to the 361
      board logits; the pass logit comes from the pooled policy features
    - value head: 1x1 conv, mean+max pooling, two linear layers, tanh

    Both heads pool rather than flatten, so the parameter count does not grow
    with the board and the value head cannot memorise exact stone layouts.
    One evaluation costs about (2 * blocks + 1) / 10 of a v1 evaluation.
    """

    feature_set = "v2"

    def __init__(
        self,
        in_channels: int = 18,
        blocks: int = 6,
        channels: int = 128,
        gpool_every: int = 3,
        board_size: int = BOARD_SIZE,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.blocks = blocks
        self.channels = channels
        self.gpool_every = gpool_every
        self.board_size = board_size
        self.action_size = board_size * board_size + 1

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.trunk = nn.Sequential(
            *(
                ResidualBlock(
                    channels,
                    global_pooling=gpool_every > 0 and (i + 1) % gpool_every == 0,
                )
                for i in range(blocks)
            )
        )

        head = 32
        self.policy_conv = nn.Sequential(
            nn.Conv2d(channels, head, kernel_size=1, bias=False),
            nn.BatchNorm2d(head),
            nn.ReLU(inplace=True),
        )
        self.policy_gpool = GlobalPoolingBias(head, pooled=head)
        self.policy_out = nn.Conv2d(head, 1, kernel_size=1)
        self.policy_pass = nn.Linear(2 * head, 1)

        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, head, kernel_size=1, bias=False),
            nn.BatchNorm2d(head),
            nn.ReLU(inplace=True),
        )
        self.value_fc = nn.Sequential(
            nn.Linear(2 * head, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(self.stem(x))

        p = self.policy_gpool(self.policy_conv(h))
        p_board = self.policy_out(p).flatten(1)  # (B, 361)
        p_pooled = torch.cat([p.mean(dim=(2, 3)), p.amax(dim=(2, 3))], dim=1)
        policy_logits = torch.cat([p_board, self.policy_pass(p_pooled)], dim=1)

        v = self.value_conv(h)
        v_pooled = torch.cat([v.mean(dim=(2, 3)), v.amax(dim=(2, 3))], dim=1)
        value = self.value_fc(v_pooled).squeeze(1)
        return policy_logits, value

    def supports_board_size(self, size: int) -> bool:
        """Any size: every layer is convolutional or pools over the board."""
        return True

    def config(self) -> dict[str, Any]:
        return {
            "arch": "v2",
            "in_channels": self.in_channels,
            "blocks": self.blocks,
            "channels": self.channels,
            "gpool_every": self.gpool_every,
        }


def build_model(config: dict[str, Any] | None = None) -> PolicyValueModel:
    """
    Build an untrained model from a checkpoint's `model_config`. Checkpoints
    without one (everything saved before v2) are v1.

    Raises:
        ValueError: if the architecture is unknown
    """
    if not config or config.get("arch", "v1") == "v1":
        return PolicyValueNetwork()
    if config["arch"] == "v2":
        kwargs = {k: v for k, v in config.items() if k != "arch"}
        return ResNetPolicyValueNetwork(**kwargs)
    raise ValueError(f"Unknown model architecture: {config['arch']!r}")
