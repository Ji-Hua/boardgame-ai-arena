"""DQN Q-network models and masked inference for Quoridor.

MLP architecture (dqn_model_v1):
    Input  → Linear(OBSERVATION_SIZE, hidden_layers[0])
    ReLU
    [Linear(hidden_layers[i], hidden_layers[i+1])  for each subsequent layer]
    ReLU
    Linear(hidden_layers[-1], ACTION_COUNT)  →  Q-values for all 209 actions

Default hidden_layers = [256, 256] (two layers of width 256).

CNN architecture (cnn_model_v1):
    Input  → [batch, C, 9, 9]  where C = CNN_CHANNELS (7 for dqn_obs_cnn_v1)
    Conv2d(C,  32, 3, padding=1) → ReLU
    Conv2d(32, 64, 3, padding=1) → ReLU
    Conv2d(64, 64, 3, padding=1) → ReLU
    Flatten → Linear(64*81, 256) → ReLU → Linear(256, 209)
    Output → Q-values for all 209 actions

Residual tower (CNN variant "tower"):
    Input  → Conv2d 3x3 + BatchNorm, then one block per entry of ``cnn_channels`` (all the same width): two 3x3
    convolutions with BatchNorm and a skip connection; every third block also reads the whole board (GlobalPool).
    Policy → Conv2d(C, 32, 1) → Flatten → Linear(32*81, dense_width) → ReLU → Linear(dense_width, 209)
    Value  → TowerValueHead on the same tower (``value_arch`` {"source": "tower", "width": N, "path": true}).

Backward compatibility:
    The ``hidden_size`` constructor argument is preserved.  Passing
    ``hidden_size=N`` and no ``hidden_layers`` is equivalent to passing
    ``hidden_layers=[N, N]``.  Old checkpoints that store only ``hidden_size``
    in ``model_config`` are automatically reconstructed with ``[N, N]``.

All inference runs on CPU by default. The device can be configured at
construction time for later GPU support.

Masked action selection:
    Illegal action Q-values are set to -infinity before argmax so they
    can never be selected. Random exploration samples only from legal ids.

Public API:
    QNetwork(hidden_size, hidden_layers, obs_size, action_count)
    CNNQNetwork(in_channels, cnn_channels, action_count)
    build_q_network(model_arch, ...)   — factory for both architectures
    DQNPolicy(network)           — greedy / epsilon-greedy action selector

    select_greedy_action(q_values, mask)         -> action_id
    select_epsilon_greedy_action(q_values, mask, epsilon, rng) -> action_id
"""

from __future__ import annotations

import math
import random as _random
from typing import Any

import torch
import torch.nn as nn

from agent_system.training.dqn.action_space import ACTION_COUNT
from agent_system.training.dqn.observation import OBSERVATION_SIZE

# ---------------------------------------------------------------------------
# Model version constants
# ---------------------------------------------------------------------------

MODEL_VERSION: str = "dqn_model_v1"
CNN_MODEL_VERSION: str = "cnn_model_v1"

# Default hidden layer width (MLP).
DEFAULT_HIDDEN_SIZE: int = 256

# Default CNN channel sizes: [conv1_out, conv2_out, conv3_out].
CNN_DEFAULT_CHANNELS: list[int] = [32, 64, 64]
CNN_VARIANTS: frozenset[str] = frozenset({"baseline", "deep", "resnet", "tower"})

# Fixed parts of the "tower" variant; a different value needs a new variant name, because checkpoints do not store them.
TOWER_POOL_EVERY: int = 3
TOWER_HEAD_CHANNELS: int = 32

# CNN board dimensions (matches Quoridor 9×9 board).
_CNN_BOARD_SIZE: int = 9

# Sentinel value used to mask illegal actions before argmax.
_ILLEGAL_Q: float = -math.inf


# ---------------------------------------------------------------------------
# Q-network
# ---------------------------------------------------------------------------

class QNetwork(nn.Module):
    """Variable-depth MLP Q-network for Quoridor DQN.

    Parameters
    ----------
    hidden_size:
        Width of hidden layers when ``hidden_layers`` is not provided.
        Kept for backward compatibility.  Default 256.
    hidden_layers:
        Explicit list of hidden layer widths, e.g. ``[256, 256]`` or
        ``[512, 512, 256]``.  If provided, ``hidden_size`` is ignored.
        Defaults to ``[hidden_size, hidden_size]``.
    obs_size:
        Input observation dimension.  Defaults to OBSERVATION_SIZE (292).
    action_count:
        Output dimension (number of discrete actions).  Defaults to ACTION_COUNT (209).

    Architecture
    ------------
    obs_size → hidden_layers[0] → ReLU → hidden_layers[1] → ReLU → … → action_count
    """

    def __init__(
        self,
        hidden_size: int = DEFAULT_HIDDEN_SIZE,
        obs_size: int = OBSERVATION_SIZE,
        action_count: int = ACTION_COUNT,
        hidden_layers: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.obs_size = obs_size
        self.action_count = action_count

        # Resolve hidden layer sizes
        if hidden_layers is not None:
            _validate_hidden_layers(hidden_layers)
            self.hidden_layers: list[int] = list(hidden_layers)
        else:
            self.hidden_layers = [hidden_size, hidden_size]

        # Keep hidden_size as the first layer width for backward compat
        self.hidden_size: int = self.hidden_layers[0]

        # Build MLP dynamically
        layers: list[nn.Module] = []
        in_dim = obs_size
        for width in self.hidden_layers:
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.ReLU())
            in_dim = width
        layers.append(nn.Linear(in_dim, action_count))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute Q-values for a single observation or a batch.

        Parameters
        ----------
        obs:
            Float tensor of shape (obs_size,) or (batch, obs_size).

        Returns
        -------
        torch.Tensor of shape (action_count,) or (batch, action_count).
        """
        return self.net(obs)

    def parameter_count(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _validate_hidden_layers(layers: list[int]) -> None:
    """Raise ValueError if hidden_layers is empty or contains non-positive values."""
    if not layers:
        raise ValueError("hidden_layers must not be empty.")
    for i, w in enumerate(layers):
        if not isinstance(w, int) or w <= 0:
            raise ValueError(
                f"hidden_layers[{i}]={w!r} is invalid: all widths must be positive integers."
            )


# ---------------------------------------------------------------------------
# CNN Q-network
# ---------------------------------------------------------------------------

class ResidualCNNBlock(nn.Module):
    """Two-convolution residual block that preserves the 9×9 board geometry."""

    def __init__(self, in_channels: int, out_channels: int, nonlinearity) -> None:
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nonlinearity(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        )
        self.skip = (
            nn.Identity() if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )
        self.activation = nonlinearity()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.activation(self.convs(obs) + self.skip(obs))


class GlobalPool(nn.Module):
    """Adds to every channel a bias computed from the means and maxima of all channels over the board, so that a 3x3
    network can react to the far side of it."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.fc = nn.Linear(2 * channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc(torch.cat((x.mean((2, 3)), x.amax((2, 3))), 1))[:, :, None, None]


class TowerBlock(nn.Module):
    """Two 3x3 convolutions with BatchNorm and a skip connection; ``pool`` adds GlobalPool between them."""

    def __init__(self, channels: int, pool: bool) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)
        self.pool = GlobalPool(channels) if pool else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.relu(self.norm1(self.conv1(x)))
        if self.pool is not None:
            y = self.pool(y)
        return torch.relu(x + self.norm2(self.conv2(y)))


class ResidualTower(nn.Module):
    """``trunk``: the shared residual blocks. ``policy``: their reduction to the policy head's input."""

    def __init__(self, in_channels: int, widths: list[int]) -> None:
        super().__init__()
        if not widths or len(set(widths)) != 1:
            raise ValueError("tower CNN needs one equal width per residual block")
        width = widths[0]
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, width, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
            *[TowerBlock(width, pool=i % TOWER_POOL_EVERY == TOWER_POOL_EVERY - 1) for i in range(len(widths))])
        self.policy = nn.Sequential(nn.Conv2d(width, TOWER_HEAD_CHANNELS, kernel_size=1), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.policy(self.trunk(x))


VALUE_SOURCES = ("hidden", "conv", "none", "tower")
# Shortest-path features from the player to move (agent_system.runtime.search.puct.path_features).
PATH_FEATURES = 6


def normalize_value_arch(arch: dict | None) -> dict | None:
    """None (original linear head) or {"source", "width"[, "path": True]} with width >= 1.

    ``path`` appends the shortest-path features to the head's input; source "none" uses them alone, source "tower"
    (only for the CNN variant "tower") always reads them.
    """
    if arch is None:
        return None
    if not isinstance(arch, dict) or set(arch) - {"source", "width", "path"} or arch.get("source", "hidden") not in VALUE_SOURCES:
        raise ValueError(f"value_arch must be {{source: {'|'.join(VALUE_SOURCES)}, width: int, path: bool}}")
    width = arch.get("width")
    if isinstance(width, bool) or not isinstance(width, int) or not 1 <= width <= 1024:
        raise ValueError("value_arch width must be an integer in [1, 1024]")
    path = arch.get("path", False)
    if not isinstance(path, bool):
        raise ValueError("value_arch path must be a boolean")
    source = arch.get("source", "hidden")
    if source == "none" and not path:
        raise ValueError("value_arch source 'none' needs path features")
    if source == "tower" and not path:
        raise ValueError("value_arch source 'tower' needs path features")
    return {"source": source, "width": width, **({"path": True} if path else {})}


class PathValueHead(nn.Module):
    """MLP over [network features, path features] plus a linear skip on the path features.

    Both output layers start at zero, so an untrained head predicts 0 like every other value head.
    """

    def __init__(self, inputs: int, width: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(inputs + PATH_FEATURES, width), nn.ReLU(), nn.Linear(width, 1))
        self.skip = nn.Linear(PATH_FEATURES, 1)
        for layer in (self.mlp[2], self.skip):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x) + self.skip(x[:, -PATH_FEATURES:])


class TowerValueHead(nn.Module):
    """The tower's value head: its output on all squares, per-channel means and maxima, and the path features."""

    def __init__(self, channels: int, width: int) -> None:
        super().__init__()
        self.channels = channels
        self.conv = nn.Sequential(nn.Conv2d(channels, TOWER_HEAD_CHANNELS, kernel_size=1), nn.ReLU())
        self.mlp = nn.Sequential(
            nn.Linear(TOWER_HEAD_CHANNELS * _CNN_BOARD_SIZE ** 2 + 2 * channels + PATH_FEATURES, width), nn.ReLU(),
            nn.Linear(width, 1))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        board = x[:, :-PATH_FEATURES].reshape(len(x), self.channels, _CNN_BOARD_SIZE, _CNN_BOARD_SIZE)
        return self.mlp(torch.cat((self.conv(board).flatten(1), board.mean((2, 3)), board.amax((2, 3)),
                                   x[:, -PATH_FEATURES:]), 1))


def build_value_head(arch: dict | None, dense_width: int, flat_size: int, tower_width: int | None = None) -> nn.Module:
    """Zero output layer: an untrained head predicts 0, never arbitrary leaf values."""
    if arch is not None and arch["source"] == "tower":
        if tower_width is None:
            raise ValueError("value_arch source 'tower' needs the CNN variant 'tower'")
        return TowerValueHead(tower_width, arch["width"])
    if arch is not None and arch.get("path"):
        return PathValueHead({"conv": flat_size, "hidden": dense_width, "none": 0}[arch["source"]], arch["width"])
    if arch is None:
        head: nn.Module = nn.Linear(dense_width, 1)
        last = head
    else:
        inputs = flat_size if arch["source"] == "conv" else dense_width
        head = nn.Sequential(nn.Linear(inputs, arch["width"]), nn.ReLU(), nn.Linear(arch["width"], 1))
        last = head[2]
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return head


def value_output_layer(head: nn.Module) -> nn.Linear:
    if isinstance(head, (PathValueHead, TowerValueHead)):
        return head.mlp[-1]
    return head if isinstance(head, nn.Linear) else head[-1]


class CNNQNetwork(nn.Module):
    """Small CNN Q-network for Quoridor DQN.

    Designed for board-tensor observations of shape [C, 9, 9] (e.g. the
    ``dqn_obs_cnn_v1`` encoder which produces [7, 9, 9] tensors).

    Architecture
    ------------
    [batch, C, 9, 9]
      → Conv2d(C,  cnn_channels[0], 3, padding=1) → ReLU
      → Conv2d(cnn_channels[0], cnn_channels[1], 3, padding=1) → ReLU
      → Conv2d(cnn_channels[1], cnn_channels[2], 3, padding=1) → ReLU
      → Flatten
      → Linear(cnn_channels[-1] * 81, 256) → ReLU
      → Linear(256, action_count)

    The spatial dimensions are preserved (same padding, stride=1) so the
    final feature map is [cnn_channels[-1], 9, 9] = cnn_channels[-1] * 81
    elements after flattening.

    Parameters
    ----------
    in_channels:
        Number of input channels (planes).  Defaults to 7 for dqn_obs_cnn_v1.
    cnn_channels:
        Output channels for each Conv2d layer.  Length determines the number
        of convolutional layers.  Defaults to [32, 64, 64].
    action_count:
        Number of output Q-values (discrete actions).  Defaults to 209.
    dense_width:
        Width of the single dense hidden layer after flatten.  Default 256.
    """

    def __init__(
        self,
        in_channels: int = 7,
        cnn_channels: list[int] | None = None,
        action_count: int = ACTION_COUNT,
        dense_width: int = 256,
        activation: str = "relu",
        hierarchical: bool = False,
        value_head: bool = False,
        variant: str = "baseline",
        value_arch: dict | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.cnn_channels: list[int] = list(cnn_channels or CNN_DEFAULT_CHANNELS)
        self.action_count = action_count
        self.dense_width = dense_width
        if variant not in CNN_VARIANTS:
            raise ValueError(f"Unsupported CNN variant: {variant}")
        self.variant = variant
        if activation not in {"relu", "leaky_relu"}:
            raise ValueError(f"Unsupported CNN activation: {activation}")
        self.activation = activation
        self.hierarchical = hierarchical
        def nonlinearity():
            return nn.ReLU() if activation == "relu" else nn.LeakyReLU(0.01)

        if variant == "baseline":
            conv_layers: list[nn.Module] = []
            ch = in_channels
            for out_ch in self.cnn_channels:
                conv_layers.append(nn.Conv2d(ch, out_ch, kernel_size=3, padding=1))
                conv_layers.append(nonlinearity())
                ch = out_ch
            self.conv = nn.Sequential(*conv_layers)
        elif variant == "tower":
            if activation != "relu":
                raise ValueError("tower CNN uses relu")
            self.conv = ResidualTower(in_channels, self.cnn_channels)
            ch = TOWER_HEAD_CHANNELS
        else:
            if len(self.cnn_channels) != 3:
                raise ValueError(f"{variant} CNN requires three block widths")
            ch = in_channels
            blocks: list[nn.Module] = []
            for out_ch in self.cnn_channels:
                if variant == "deep":
                    blocks.extend((
                        nn.Conv2d(ch, out_ch, kernel_size=3, padding=1),
                        nonlinearity(),
                        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                        nonlinearity(),
                    ))
                else:
                    blocks.append(ResidualCNNBlock(ch, out_ch, nonlinearity))
                ch = out_ch
            self.conv = nn.Sequential(*blocks)

        # Dense head
        flat_size = ch * _CNN_BOARD_SIZE * _CNN_BOARD_SIZE
        self.head = nn.Sequential(
            nn.Linear(flat_size, dense_width),
            nonlinearity(),
            nn.Linear(dense_width, action_count),
        )
        self.action_type_head = nn.Linear(dense_width, 2) if hierarchical else None
        # Optional outcome head; the existing actor's parameter names stay intact.
        # ``value_arch`` None keeps the original Linear(dense_width, 1) on the policy hidden layer;
        # {"source": "hidden" | "conv", "width": N} adds an MLP with N hidden units on that input.
        self.value_arch = normalize_value_arch(value_arch) if value_head else None
        self.value_head = build_value_head(
            self.value_arch, dense_width, flat_size,
            self.cnn_channels[0] if variant == "tower" else None) if value_head else None

    def forward_policy_value(self, obs: torch.Tensor, path: torch.Tensor | None = None):
        """Policy logits and bounded outcome from the observation player's view.

        ``path`` holds the shortest-path features of the same states; only path-aware value heads use it.
        """
        if self.value_head is None:
            raise ValueError("Checkpoint has no value head")
        single = obs.dim() == 3
        x = obs.unsqueeze(0) if single else obs
        if single and path is not None:
            path = path.unsqueeze(0)
        conv, trunk = self._board_features(x)
        hidden = self.head[1](self.head[0](conv))
        policy = self.head[2](hidden)
        value = self.value_head(self._value_input(conv, hidden, path, trunk)).squeeze(-1).tanh()
        return (policy[0], value[0]) if single else (policy, value)

    @property
    def value_source(self) -> str:
        return (self.value_arch or {}).get("source", "hidden")

    @property
    def value_path(self) -> bool:
        """Whether the value head also reads shortest-path features."""
        return bool((self.value_arch or {}).get("path"))

    def _board_features(self, x):
        """(the policy head's input, the tower's own output or None), both flattened."""
        if self.variant != "tower":
            return self.conv(x).flatten(1), None
        trunk = self.conv.trunk(x)
        return self.conv.policy(trunk).flatten(1), trunk.flatten(1)

    def _value_input(self, conv, hidden, path, trunk=None):
        source = self.value_source
        features = {"conv": conv, "hidden": hidden, "tower": trunk}[source] if source != "none" else conv[:, :0]
        if not self.value_path:
            return features
        if path is None or path.shape != (len(features), PATH_FEATURES):
            raise ValueError(f"This value head needs {PATH_FEATURES} path features per state "
                             "(agent_system.runtime.search.puct.path_features)")
        return torch.cat((features, path.to(features.dtype)), 1)

    def value_features(self, obs: torch.Tensor, path: torch.Tensor | None = None) -> torch.Tensor:
        """The value head's input for a batch (actor layers, plus path features for path-aware heads)."""
        conv, trunk = self._board_features(obs)
        hidden = self.head[1](self.head[0](conv)) if self.value_source == "hidden" else None
        return self._value_input(conv, hidden, path, trunk)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute Q-values for a single observation or a batch.

        Parameters
        ----------
        obs:
            Float tensor of shape ``(C, 9, 9)`` (single) or
            ``(batch, C, 9, 9)`` (batch).

        Returns
        -------
        torch.Tensor of shape ``(action_count,)`` or ``(batch, action_count)``.
        """
        return self.forward_heads(obs)[0]

    def forward_heads(self, obs: torch.Tensor):
        """Raw action Q and optional [pawn, wall] Q; neither is a probability."""
        single = obs.dim() == 3
        if single:
            obs = obs.unsqueeze(0)          # → (1, C, 9, 9)
        x = self.conv(obs)                  # → (B, cnn_channels[-1], 9, 9)
        x = x.flatten(1)                    # → (B, cnn_channels[-1]*81)
        hidden = self.head[1](self.head[0](x))
        q = self.head[2](hidden)
        type_q = self.action_type_head(hidden) if self.action_type_head is not None else None
        if single:
            q = q.squeeze(0)                # → (action_count,)
            type_q = type_q.squeeze(0) if type_q is not None else None
        return q, type_q

    def parameter_count(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def build_q_network(
    model_arch: str,
    action_count: int = ACTION_COUNT,
    *,
    # MLP-specific
    obs_size: int = OBSERVATION_SIZE,
    hidden_layers: list[int] | None = None,
    # CNN-specific
    in_channels: int = 7,
    cnn_channels: list[int] | None = None,
    dense_width: int = 256,
    cnn_activation: str = "relu",
    cnn_hierarchical: bool = False,
    cnn_variant: str = "baseline",
) -> "QNetwork | CNNQNetwork":
    """Construct a Q-network for the requested architecture.

    Parameters
    ----------
    model_arch:
        ``"mlp"`` — builds :class:`QNetwork`.
        ``"cnn"`` — builds :class:`CNNQNetwork`.
    action_count:
        Number of discrete output actions.  Defaults to 209.
    obs_size:
        MLP input dimension (ignored for CNN).  Defaults to OBSERVATION_SIZE.
    hidden_layers:
        MLP hidden layer widths (ignored for CNN).  Defaults to [256, 256].
    in_channels:
        CNN input channel count (ignored for MLP).  Defaults to 7.
    cnn_channels:
        CNN conv-layer channel counts (ignored for MLP).  Defaults to
        CNN_DEFAULT_CHANNELS = [32, 64, 64].
    dense_width:
        CNN dense hidden layer width (ignored for MLP).  Defaults to 256.

    Returns
    -------
    QNetwork or CNNQNetwork depending on *model_arch*.

    Raises
    ------
    ValueError:
        If *model_arch* is not ``"mlp"`` or ``"cnn"``.
    """
    if model_arch == "mlp":
        _hl = list(hidden_layers) if hidden_layers else [DEFAULT_HIDDEN_SIZE, DEFAULT_HIDDEN_SIZE]
        return QNetwork(hidden_layers=_hl, obs_size=obs_size, action_count=action_count)
    if model_arch == "cnn":
        return CNNQNetwork(
            in_channels=in_channels,
            cnn_channels=cnn_channels,
            action_count=action_count,
            dense_width=dense_width,
            activation=cnn_activation,
            hierarchical=cnn_hierarchical,
            variant=cnn_variant,
        )
    raise ValueError(
        f"Unknown model_arch '{model_arch}'. Expected 'mlp' or 'cnn'."
    )


def network_outputs(network, obs):
    return network.forward_heads(obs) if isinstance(network, CNNQNetwork) else (network(obs), None)


def route_mask(type_q, legal_mask):
    """Choose one available category before comparing individual action Qs."""
    available = torch.stack((legal_mask[..., :81].any(-1), legal_mask[..., 81:].any(-1)), -1)
    chosen_type = type_q.masked_fill(~available, -torch.inf).argmax(-1)
    groups = (torch.arange(legal_mask.shape[-1], device=legal_mask.device) >= 81).long()
    routed = legal_mask & (groups == chosen_type.unsqueeze(-1))
    return routed, available, chosen_type


def policy_argmax(q, mask, type_q=None):
    allowed = route_mask(type_q, mask)[0] if type_q is not None else mask
    return q.masked_fill(~allowed, -torch.inf).argmax(-1)


def select_policy_action(q, mask, *, type_q=None, epsilon=0., rng=None):
    if type_q is None:
        return select_epsilon_greedy_action(q, mask, epsilon=epsilon, rng=rng)
    _validate_mask(mask)
    rng = rng or _random.Random()
    if rng.random() < epsilon:
        # Uniform over available categories, then uniform within that category.
        # A category with 128 actions gets the same probability as one with 3.
        groups = [[i for i, valid in enumerate(mask) if valid and (i >= 81) == kind] for kind in (False, True)]
        return rng.choice(rng.choice([group for group in groups if group]))
    return int(policy_argmax(q, torch.as_tensor(mask, dtype=torch.bool, device=q.device), type_q))


# ---------------------------------------------------------------------------
# Masked action selection helpers (pure functions, no model dependency)
# ---------------------------------------------------------------------------

def select_greedy_action(
    q_values: torch.Tensor,
    mask: list[bool],
) -> int:
    """Return the legal action id with the highest Q-value.

    Parameters
    ----------
    q_values:
        1-D float tensor of shape (ACTION_COUNT,).
    mask:
        Boolean list of length ACTION_COUNT. True = legal.

    Returns
    -------
    int action_id with the highest Q-value among legal actions.

    Raises
    ------
    ValueError:
        If mask length does not match ACTION_COUNT, or if no legal action exists.
    """
    _validate_mask(mask)
    masked_q = _apply_mask(q_values, mask)
    return int(masked_q.argmax().item())


def select_epsilon_greedy_action(
    q_values: torch.Tensor,
    mask: list[bool],
    epsilon: float = 0.0,
    rng: _random.Random | None = None,
) -> int:
    """Return a legal action id using epsilon-greedy selection.

    With probability epsilon, sample uniformly from legal action ids.
    Otherwise, return the greedy (highest-Q legal) action.

    Parameters
    ----------
    q_values:
        1-D float tensor of shape (ACTION_COUNT,).
    mask:
        Boolean list of length ACTION_COUNT. True = legal.
    epsilon:
        Exploration probability in [0.0, 1.0].
    rng:
        Optional ``random.Random`` instance for reproducible exploration.
        Uses the module-level random if None.

    Raises
    ------
    ValueError:
        If mask length does not match ACTION_COUNT, or if no legal action exists.
    """
    _validate_mask(mask)
    legal_ids = [i for i, v in enumerate(mask) if v]

    if not legal_ids:
        raise ValueError("No legal actions available (mask is all False).")

    if epsilon > 0.0:
        rand_val = rng.random() if rng is not None else _random.random()
        if rand_val < epsilon:
            return rng.choice(legal_ids) if rng is not None else _random.choice(legal_ids)

    return select_greedy_action(q_values, mask)


# ---------------------------------------------------------------------------
# DQNPolicy — combines network + masked selection
# ---------------------------------------------------------------------------

class DQNPolicy:
    """Combines QNetwork inference with masked epsilon-greedy action selection.

    This is the minimal inference helper needed by the training loop
    and rollout tests. It is not a registered runtime agent.

    Parameters
    ----------
    network:
        A QNetwork (or compatible module with the same forward signature).
    device:
        torch.device or string. Defaults to CPU.
    """

    def __init__(
        self,
        network: QNetwork,
        device: torch.device | str = "cpu",
    ) -> None:
        self._network = network
        self._device = torch.device(device)
        self._network.to(self._device)
        self._network.eval()

    def select_action(
        self,
        observation: list[float],
        mask: list[bool],
        epsilon: float = 0.0,
        rng: _random.Random | None = None,
    ) -> int:
        """Select an action for the current observation and legal mask.

        Parameters
        ----------
        observation:
            Encoded observation as list[float] of length OBSERVATION_SIZE.
        mask:
            Legal action mask as list[bool] of length ACTION_COUNT.
        epsilon:
            Exploration probability. 0.0 = fully greedy.
        rng:
            Optional random.Random for reproducible exploration.

        Returns
        -------
        int action_id in [0, ACTION_COUNT).
        """
        obs_tensor = torch.tensor(observation, dtype=torch.float32, device=self._device)
        with torch.no_grad():
            q_values, type_q = network_outputs(self._network, obs_tensor)

        return select_policy_action(q_values, mask, type_q=type_q, epsilon=epsilon, rng=rng)

    @property
    def network(self) -> QNetwork:
        """The underlying QNetwork module."""
        return self._network

    @property
    def device(self) -> torch.device:
        """The device the network runs on."""
        return self._device


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_mask(mask: list[bool]) -> None:
    if len(mask) != ACTION_COUNT:
        raise ValueError(
            f"Mask length {len(mask)} does not match ACTION_COUNT {ACTION_COUNT}."
        )
    legal_ids = [i for i, v in enumerate(mask) if v]
    if not legal_ids:
        raise ValueError("No legal actions available (mask is all False).")


def _apply_mask(q_values: torch.Tensor, mask: list[bool]) -> torch.Tensor:
    """Return a copy of q_values with illegal positions set to -inf."""
    illegal_mask = torch.tensor(
        [not v for v in mask], dtype=torch.bool, device=q_values.device
    )
    masked = q_values.clone()
    masked[illegal_mask] = _ILLEGAL_Q
    return masked
