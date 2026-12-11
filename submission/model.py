"""
The common spec every model follows (BaseModel) + model registry + built-in model (ACT).

How to add a new model (just add one class at the very bottom of this file):

    @register_model("my_model")
    class MyModel(BaseModel):
        def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, lr_scale=1.0):  # hyperparameters are free
            super().__init__(chunk_size)
            ...

        def compute_loss(self, batch):
            ...
            return loss, {"recon": recon.item()}      # (scalar loss tensor, dict for logging)

        @torch.no_grad()
        def predict(self, obs):
            ...
            return actions                             # (B, chunk_size, 7) normalized actions

Then you can immediately run:

    python train.py --model my_model --out checkpoint/my_model
    python evaluate_multitask.py --ckpt-dir checkpoint/my_model

There is no need to modify train.py / policy.py / evaluate_*.py (the model name and
constructor arguments are saved in the checkpoint, and policy.ModelPolicy uses them to
rebuild the model).

Input/output spec (batch / obs dictionaries)
--------------------------------------------
The batch of training `compute_loss(batch)` and the obs of inference `predict(obs)` use
the same keys (inference has no "actions" or "is_pad"). All tensors are already on the
same device as the model.

    "front":       (B, 3, 240, 320) float32, [0, 1] RGB front camera
    "wrist":       (B, 3, 240, 320) float32, [0, 1] RGB wrist camera
    "state":       (B, 7) float32, normalized (joint1~6 + gripper)
    "instruction": list[str], length B - the raw text as-is. The model handles
                   tokenization itself (the tokenizer/vocab must be built inside the
                   model so that the checkpoint alone can restore it)
    "actions":     (B, chunk_size, 7) float32, normalized ground-truth action chunk  [training only]
    "is_pad":      (B, chunk_size) bool, True = padding filled in past the end of the episode [training only]

The (B, chunk_size, 7) that `predict` returns is **normalized values**. De-normalization
(action_mean/std) and chunk stitching (temporal ensembling) are done by policy.ModelPolicy.
A model with chunk_size=1 (one that emits per step) can be used with the same spec.

Note: task_id is not passed in anywhere. Language conditioning comes only from the
instruction string (see text_utils.py). If a model is made to use task_id, evaluating
language understanding becomes meaningless.

The model arguments saved in the checkpoint (model_kwargs) are all of __init__'s
arguments (including defaults, excluding chunk_size). The values actually used for
training (including defaults you edited directly in this file) are recorded as-is
(see resolve_kwargs).
"""
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

import text_utils as tu
from tasks import TASKS

DEFAULT_CHUNK_SIZE = 50  # predicts 2.5 s worth of actions at once (at 20Hz)
STATE_DIM = 7
ACTION_DIM = 7


# ---------------------------------------------------------------------------
# Common spec + registry
# ---------------------------------------------------------------------------
class BaseModel(nn.Module):
    """Parent of all student models. Only compute_loss / predict need to be implemented."""

    val_metric = "loss"
    # The next three are all optional - leaving the defaults makes the model behave like ACT.
    autocast_bf16 = False   # if True, the forward pass is automatically computed in bf16 during training (saves speed/memory)
    grad_clip_norm = None   # if set, gradients are clipped to this norm during training
    replan_every = 1        # during evaluation, call predict() again only once every this many steps (for slow models)

    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE):
        super().__init__()
        self.chunk_size = chunk_size

    def compute_loss(self, batch):
        """Returns: (loss: scalar tensor, metrics: {name: float})."""
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, obs):
        """Returns: (B, chunk_size, 7) normalized actions. See the module docstring at the top."""
        raise NotImplementedError

    def configure_optimizer(self, lr):
        """Override if you need backbone freezing, per-layer lr, etc. Default is AdamW."""
        params = [p for p in self.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)


MODELS = {}


def register_model(name):
    def deco(cls):
        if name in MODELS:
            raise ValueError(f'Model name "{name}" is already registered')
        MODELS[name] = cls
        return cls
    return deco


def build_model(name, **kwargs):
    if name not in MODELS:
        raise KeyError(f'Model "{name}" not found. Registered models: {sorted(MODELS)}')
    return MODELS[name](**kwargs)


def resolve_kwargs(name, **kwargs):
    """Merge the values given explicitly in kwargs with the __init__ defaults and return
    all arguments that will actually apply. The model_kwargs that train.py saves in the
    checkpoint use this result - so that the hyperparameters actually used are always
    recorded as-is, even if you edited the __init__ defaults directly in the code."""
    sig = inspect.signature(MODELS[name].__init__)
    bound = sig.bind_partial(None, **kwargs)  # None: fills the self slot
    bound.apply_defaults()
    resolved = dict(bound.arguments)
    resolved.pop("self")
    return resolved


# ---------------------------------------------------------------------------
# Default model based on ACT (Action Chunking with Transformers, Zhao et al. 2023)
#
# In one sentence: a transformer model that looks at 2 cameras + the robot state +
# the instruction sentence and predicts chunk_size future actions at once.
#
# - Vision: the ResNet18 architecture, randomly initialized without ImageNet weights
#   (trained from scratch)
# - Language: the instruction sentence is split into words (text_utils.py) and read in
#   order by a GRU, which summarizes it into a single sentence vector (InstructionEncoder)
# - The 2 images + state + language + CVAE latent are all concatenated as tokens and fed
#   to a TransformerEncoder, and a TransformerDecoder extracts chunk_size future actions
#   at once using learned queries
# - CVAE latent z: during training only, it extracts "in what style this demonstration
#   moved" and feeds it to the decoder. At inference there are no ground-truth actions,
#   so z=0 is simply used.
# ---------------------------------------------------------------------------
def _resnet18_backbone():
    """Take only the torchvision ResNet18 "architecture" with weights=None (random
    initialization), so it is trained from scratch. avgpool/fc are removed and only
    the last conv feature map (512 channels) is used."""
    net = torchvision.models.resnet18(weights=None)
    return nn.Sequential(
        net.conv1, net.bn1, net.relu, net.maxpool,
        net.layer1, net.layer2, net.layer3, net.layer4,
    )  # (B, 512, H/32, W/32)


class VisionTokenizer(nn.Module):
    """Image -> (B, n_tokens, d_model) token sequence. A learned 2D positional embedding
    is added for each spatial position so the transformer can use "where" information."""

    def __init__(self, d_model, grid=(4, 5), cnn_dim=512):
        super().__init__()
        self.backbone = _resnet18_backbone()
        self.pool = nn.AdaptiveAvgPool2d(grid)
        self.proj = nn.Linear(cnn_dim, d_model)
        gh, gw = grid
        self.pos_embed = nn.Parameter(torch.randn(gh * gw, d_model) * 0.02)

    def forward(self, img):
        x = self.backbone(img)            # (B, cnn_dim, H', W')
        x = self.pool(x)                  # (B, cnn_dim, gh, gw)
        x = x.flatten(2).transpose(1, 2)  # (B, gh*gw, cnn_dim)
        x = self.proj(x) + self.pos_embed
        return x


class CVAEEncoder(nn.Module):
    """Used only during training: (state, ground-truth action chunk) -> (mu, logvar) of the
    latent z. Not called at inference; z=0 is substituted instead."""

    def __init__(self, d_model, state_dim, action_dim, latent_dim, chunk_size, nhead=4, num_layers=2):
        super().__init__()
        self.state_proj = nn.Linear(state_dim, d_model)
        self.action_proj = nn.Linear(action_dim, d_model)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1 + 1 + chunk_size, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=4 * d_model,
                                            batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, 2 * latent_dim)
        self.latent_dim = latent_dim

    def forward(self, state, action_chunk, is_pad=None):
        """is_pad: (B, T) bool, marks padding (positions where the last action was
        repeated because the episode was short). Makes attention ignore those positions -
        otherwise the fake filled-in values would be attended to as if real, distorting
        the latent z."""
        B = state.shape[0]
        s = self.state_proj(state).unsqueeze(1)          # (B,1,d)
        a = self.action_proj(action_chunk)                # (B,T,d)
        cls = self.cls.expand(B, -1, -1)                  # (B,1,d)
        x = torch.cat([cls, s, a], dim=1) + self.pos_embed
        key_padding_mask = None
        if is_pad is not None:
            not_pad = torch.zeros(B, 2, dtype=torch.bool, device=x.device)  # cls and state are always valid
            key_padding_mask = torch.cat([not_pad, is_pad], dim=1)
        out = self.encoder(x, src_key_padding_mask=key_padding_mask)
        mu_logvar = self.head(out[:, 0])                  # use only the CLS token
        mu, logvar = mu_logvar.chunk(2, dim=-1)
        return mu, logvar


class InstructionEncoder(nn.Module):
    """Instruction token id sequence -> a single (B, d_model) sentence vector.
    A GRU (Gated Recurrent Unit) reads the sequence in order, only up to its true length,
    and the last hidden state is used - to distinguish sentences with the same word
    "composition" but a different order (e.g., task5 "pick up the block on the plate
    and put it in the basket" vs task7 "pick up the block in the basket and
    put it in the plate")."""

    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.gru = nn.GRU(input_size=d_model, hidden_size=d_model, batch_first=True)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, token_ids, token_mask):
        """token_ids, token_mask: (B, L) long/float, mask=1 means a real word."""
        lengths = token_mask.sum(dim=1).long().clamp_min(1).cpu()
        emb = self.embed(token_ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.proj(hidden[-1])


@register_model("act")
class ACT(BaseModel):
    # Uses "action_mae" as the validation metric - computed with predict() (z=0, inference
    # without ground-truth actions) so it sees the same conditions as actual evaluation.
    # The recon value in compute_loss() is computed with a z that the CVAE made after
    # "seeing" the ground-truth actions, so it is always better than reality (optimistic)
    # and cannot be used as a validation metric.
    val_metric = "action_mae"

    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, d_model=128, latent_dim=32,
                 nhead=4, enc_layers=4, dec_layers=2, kl_weight=10.0, img_scale=0.5):
        """img_scale: downsamples front/wrist by this factor before they go into the
        backbone (ResNet18) to speed up training/inference. VisionTokenizer fixes the
        number of tokens with AdaptiveAvgPool2d so it accepts any resolution as-is;
        resizing only here means train.py/policy.py/env.py need no changes, and the
        same resolution always goes into training and inference (roll-out) (no
        mismatch). With img_scale=0.5 (default), 240x320 -> 120x160, and the ResNet
        compute drops to roughly 1/4. img_scale=1.0 disables resizing."""
        super().__init__(chunk_size)
        self.kl_weight = kl_weight
        self.img_scale = img_scale
        # Build the instruction vocabulary from the 10 task sentences (tasks.TASKS).
        # After training, this vocabulary is saved as-is in the checkpoint too, so that
        # even if the sentences in tasks.py change later, already-trained models are unaffected.
        self.word2idx = tu.build_vocab(TASKS)
        self.max_len = tu.MAX_LEN

        self.front_tok = VisionTokenizer(d_model)
        self.wrist_tok = VisionTokenizer(d_model)
        self.state_proj = nn.Linear(STATE_DIM, d_model)
        self.latent_proj = nn.Linear(latent_dim, d_model)
        self.latent_dim = latent_dim
        self.instr_encoder = InstructionEncoder(len(self.word2idx), d_model)

        self.cvae_encoder = CVAEEncoder(d_model, STATE_DIM, ACTION_DIM, latent_dim, chunk_size, nhead)

        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=4 * d_model,
                                                batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers)

        self.query_embed = nn.Parameter(torch.randn(chunk_size, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward=4 * d_model,
                                                batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)

        self.action_head = nn.Linear(d_model, ACTION_DIM)

    def _tokenize(self, instructions, device):
        ids, mask = zip(*(tu.encode(s, self.word2idx, self.max_len) for s in instructions))
        return (torch.tensor(ids, dtype=torch.long, device=device),
                torch.tensor(mask, dtype=torch.float32, device=device))

    def _resize(self, img):
        return F.interpolate(img, scale_factor=self.img_scale, mode="bilinear",
                              align_corners=False)

    def _forward(self, front, wrist, state, instructions, action_chunk=None, is_pad=None):
        if self.img_scale != 1.0:
            front, wrist = self._resize(front), self._resize(wrist)
        B = state.shape[0]
        if action_chunk is not None:
            mu, logvar = self.cvae_encoder(state, action_chunk, is_pad)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        else:
            mu = logvar = None
            z = torch.zeros(B, self.latent_dim, device=state.device, dtype=state.dtype)

        instr_ids, instr_mask = self._tokenize(instructions, state.device)
        src = torch.cat([
            self.front_tok(front),
            self.wrist_tok(wrist),
            self.state_proj(state).unsqueeze(1),
            self.latent_proj(z).unsqueeze(1),
            self.instr_encoder(instr_ids, instr_mask).unsqueeze(1),
        ], dim=1)
        memory = self.transformer_encoder(src)
        queries = self.query_embed.unsqueeze(0).expand(B, -1, -1)
        decoded = self.transformer_decoder(queries, memory)
        return self.action_head(decoded), mu, logvar

    def compute_loss(self, batch):
        target = batch["actions"]
        pred, mu, logvar = self._forward(batch["front"], batch["wrist"], batch["state"],
                                          batch["instruction"], action_chunk=target,
                                          is_pad=batch["is_pad"])
        # Default loss function based on the ACT paper: recon (L1) + kl_weight * kl.

        # recon: how much the predicted actions differ from the ground-truth actions
        # (L1 error) - this is the "ordinary" regression loss. Padding (is_pad) positions
        # are fake values, so they are excluded. (It sums over the 7 dimensions of a step,
        # so it is 7x larger than a per-dimension average.)

        # kl: a regularization term that keeps the CVAE latent z from straying away from
        # the neighborhood of z=0 (standard normal distribution) used at inference.
        valid = (~batch["is_pad"]).unsqueeze(-1).float()  # (B, chunk_size, 1)
        recon = (torch.abs(pred - target) * valid).sum() / valid.sum().clamp_min(1.0)
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean()
        return recon + self.kl_weight * kl, {"recon": recon.item(), "kl": kl.item()}

    @torch.no_grad()
    def predict(self, obs):
        pred, _, _ = self._forward(obs["front"], obs["wrist"], obs["state"], obs["instruction"])
        return pred


# ---------------------------------------------------------------------------
# Add new models below here as @register_model("name") classes
# ---------------------------------------------------------------------------
import math
import os



class ACTHiRes(ACT):
    """Resolution experiment A: ACT with full-resolution images and the full feature grid.

    The images are not downscaled (img_scale=1.0). A 240x320 image gives an 8x10 ResNet18
    feature map, and the vision tokenizer keeps all 80 cells of each camera as tokens
    (ACT: 120x160 images, 4x5 = 20 tokens for each camera). Everything else equals ACT.
    grid_h and grid_w are two integers because train.py stores the arguments in config.json.
    """

    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, d_model=128, latent_dim=32,
                 nhead=4, enc_layers=4, dec_layers=2, kl_weight=10.0, img_scale=1.0,
                 grid_h=8, grid_w=10):
        super().__init__(chunk_size=chunk_size, d_model=d_model, latent_dim=latent_dim,
                         nhead=nhead, enc_layers=enc_layers, dec_layers=dec_layers,
                         kl_weight=kl_weight, img_scale=img_scale)
        self.front_tok = VisionTokenizer(d_model, grid=(grid_h, grid_w))
        self.wrist_tok = VisionTokenizer(d_model, grid=(grid_h, grid_w))


class ACTHiResAug(ACTHiRes):
    """Variant D: act_hires with a random image shift during training.

    In training mode, compute_loss pads each image by aug_shift pixels (edge values repeated) and
    takes a random crop of the original size. The shift is an integer number of pixels, drawn
    separately for each sample and each camera. Validation and predict() do not use it.
    """

    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, d_model=128, latent_dim=32,
                 nhead=4, enc_layers=4, dec_layers=2, kl_weight=10.0, img_scale=1.0,
                 grid_h=8, grid_w=10, aug_shift=8):
        super().__init__(chunk_size=chunk_size, d_model=d_model, latent_dim=latent_dim,
                         nhead=nhead, enc_layers=enc_layers, dec_layers=dec_layers,
                         kl_weight=kl_weight, img_scale=img_scale, grid_h=grid_h, grid_w=grid_w)
        self.aug_shift = aug_shift

    def _random_shift(self, img):
        n, _, h, w = img.shape
        p = self.aug_shift
        img = F.pad(img, (p, p, p, p), mode="replicate")
        dy = torch.randint(0, 2 * p + 1, (n, 1, 1), device=img.device)
        dx = torch.randint(0, 2 * p + 1, (n, 1, 1), device=img.device)
        rows = torch.arange(h, device=img.device).view(1, h, 1) + dy      # (n, h, 1)
        cols = torch.arange(w, device=img.device).view(1, 1, w) + dx      # (n, 1, w)
        batch_idx = torch.arange(n, device=img.device).view(n, 1, 1)
        return img[batch_idx, :, rows, cols].permute(0, 3, 1, 2)           # (n, c, h, w)

    def compute_loss(self, batch):
        if self.training and self.aug_shift > 0:
            batch = dict(batch, front=self._random_shift(batch["front"]),
                         wrist=self._random_shift(batch["wrist"]))
        return super().compute_loss(batch)


# ---------------------------------------------------------------------------
# Round 2: one configurable class. Each registered name below changes the defaults only.
# ---------------------------------------------------------------------------
class _PlusVisionTokenizer(VisionTokenizer):
    """VisionTokenizer with two options.

    imagenet_norm: normalize the [0, 1] RGB input with the ImageNet mean and std.
    film: modulate the ResNet18 feature maps by the instruction vector (FiLM). After layer3 and
    after layer4, each channel becomes x * (1 + gamma) + beta, where gamma and beta are linear
    functions of the instruction vector. The two linear layers start at zero, so the tokenizer
    starts as the plain VisionTokenizer."""

    def __init__(self, d_model, grid=(4, 5), cnn_dim=512, film=False, imagenet_norm=False):
        super().__init__(d_model, grid=grid, cnn_dim=cnn_dim)
        self.use_film = film
        self.imagenet_norm = imagenet_norm
        if imagenet_norm:
            self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        if film:
            self.film3 = nn.Linear(d_model, 2 * 256)
            self.film4 = nn.Linear(d_model, 2 * cnn_dim)
            for layer in (self.film3, self.film4):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    @staticmethod
    def _film(x, params):
        gamma, beta = params.chunk(2, dim=-1)
        return x * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]

    def forward(self, img, cond=None):
        if self.imagenet_norm:
            img = (img - self.img_mean) / self.img_std
        if not self.use_film:
            return super().forward(img)
        x = self.backbone[:6](img)                               # conv1 ... layer2
        x = self._film(self.backbone[6](x), self.film3(cond))    # layer3
        x = self._film(self.backbone[7](x), self.film4(cond))    # layer4
        x = self.pool(x).flatten(2).transpose(1, 2)
        return self.proj(x) + self.pos_embed


class ACTPlus(ACTHiResAug):
    """act_hires_aug with optional parts. All options are __init__ arguments, so train.py saves
    them in config.json and the checkpoint rebuilds itself.

    Training options (they change the weights):
      aug_shift   random image shift in pixels during training (0 = off), see ACTHiResAug.
      film        instruction FiLM in both camera backbones, see _PlusVisionTokenizer.
      imagenet    start both ResNet18 backbones from the torchvision IMAGENET1K_V1 weights
                  (loaded once in configure_optimizer; declare them in manifest.json).

    Inference options (they do not change the training loss or the trained weights):
      replan_every  policy.ModelPolicy asks for a new chunk every this many steps (BaseModel hook).
      grip_snap     predict() makes the gripper value of a chunk binary when it is called without
                    target actions (rollout). Validation in train.py passes the target actions and
                    gets the plain prediction. The threshold is the middle between the lowest and
                    the highest normalized gripper target seen in training (buffers grip_lo and
                    grip_hi; they are raw gripper command 0 and 1). The output is far outside the
                    range (grip_snap_gain ranges below grip_lo or above grip_hi; gain 2 gives raw
                    gripper command -2 or 3), so the weighted average of overlapping chunks in
                    policy.py is a weighted vote, and the environment clips the result to exactly
                    0 or 1. This relies on that clip. Set grip_snap to false in config.json for a
                    controller that does not clip, or for a gripper command that is not binary.
    """

    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, d_model=128, latent_dim=32,
                 nhead=4, enc_layers=4, dec_layers=2, kl_weight=10.0, img_scale=1.0,
                 grid_h=8, grid_w=10, aug_shift=8, film=False, imagenet=False,
                 replan_every=20, grip_snap=False, grip_snap_gain=2.0):
        super().__init__(chunk_size=chunk_size, d_model=d_model, latent_dim=latent_dim,
                         nhead=nhead, enc_layers=enc_layers, dec_layers=dec_layers,
                         kl_weight=kl_weight, img_scale=img_scale, grid_h=grid_h, grid_w=grid_w,
                         aug_shift=aug_shift)
        self.use_film = film
        self.imagenet = imagenet
        if film or imagenet:
            self.front_tok = _PlusVisionTokenizer(d_model, grid=(grid_h, grid_w), film=film, imagenet_norm=imagenet)
            self.wrist_tok = _PlusVisionTokenizer(d_model, grid=(grid_h, grid_w), film=film, imagenet_norm=imagenet)
        if imagenet:
            self.register_buffer("pretrained_loaded", torch.zeros((), dtype=torch.bool))
        self.replan_every = int(replan_every)
        self.grip_snap = bool(grip_snap)
        self.grip_snap_gain = float(grip_snap_gain)
        self.register_buffer("grip_lo", torch.tensor(float("inf")))
        self.register_buffer("grip_hi", torch.tensor(float("-inf")))

    def configure_optimizer(self, lr):
        if self.imagenet and not bool(self.pretrained_loaded):
            net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
            src = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                                net.layer1, net.layer2, net.layer3, net.layer4).state_dict()
            self.front_tok.backbone.load_state_dict(src)
            self.wrist_tok.backbone.load_state_dict(src)
            self.pretrained_loaded.fill_(True)
            print("act_plus: loaded ImageNet ResNet18 weights into both camera backbones")
        return super().configure_optimizer(lr)

    def _forward(self, front, wrist, state, instructions, action_chunk=None, is_pad=None):
        if not self.use_film:
            return super()._forward(front, wrist, state, instructions, action_chunk, is_pad)
        if self.img_scale != 1.0:
            front, wrist = self._resize(front), self._resize(wrist)
        B = state.shape[0]
        if action_chunk is not None:
            mu, logvar = self.cvae_encoder(state, action_chunk, is_pad)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        else:
            mu = logvar = None
            z = torch.zeros(B, self.latent_dim, device=state.device, dtype=state.dtype)
        instr_ids, instr_mask = self._tokenize(instructions, state.device)
        instr = self.instr_encoder(instr_ids, instr_mask)
        src = torch.cat([
            self.front_tok(front, instr),
            self.wrist_tok(wrist, instr),
            self.state_proj(state).unsqueeze(1),
            self.latent_proj(z).unsqueeze(1),
            instr.unsqueeze(1),
        ], dim=1)
        memory = self.transformer_encoder(src)
        queries = self.query_embed.unsqueeze(0).expand(B, -1, -1)
        decoded = self.transformer_decoder(queries, memory)
        return self.action_head(decoded), mu, logvar

    def compute_loss(self, batch):
        if self.training:   # record the range of the normalized gripper targets (no effect on the loss)
            with torch.no_grad():
                grip = batch["actions"][..., ACTION_DIM - 1][~batch["is_pad"]]
                if grip.numel() > 0:
                    self.grip_lo.copy_(torch.minimum(self.grip_lo, grip.min().to(self.grip_lo.dtype)))
                    self.grip_hi.copy_(torch.maximum(self.grip_hi, grip.max().to(self.grip_hi.dtype)))
        return super().compute_loss(batch)

    @torch.no_grad()
    def predict(self, obs):
        pred = super().predict(obs)
        if self.grip_snap and "actions" not in obs and bool(self.grip_hi > self.grip_lo):
            lo, hi = self.grip_lo.to(pred.dtype), self.grip_hi.to(pred.dtype)
            margin = self.grip_snap_gain * (hi - lo)
            grip = pred[..., ACTION_DIM - 1]
            pred = pred.clone()
            pred[..., ACTION_DIM - 1] = torch.where(grip > 0.5 * (lo + hi), hi + margin, lo - margin)
        return pred


class ACTPlusD256(ACTPlus):
    """Round 2: act_hires_d256_aug (B + D) with a replan interval and an optional gripper snap.
    The defaults of this file are the submitted inference setting: replan_every 20, no gripper snap.
    The training equals act_hires_d256_aug."""

    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, d_model=256, latent_dim=32,
                 nhead=8, enc_layers=4, dec_layers=2, kl_weight=10.0, img_scale=1.0,
                 grid_h=8, grid_w=10, aug_shift=8, film=False, imagenet=False,
                 replan_every=20, grip_snap=False, grip_snap_gain=2.0):
        super().__init__(chunk_size=chunk_size, d_model=d_model, latent_dim=latent_dim, nhead=nhead,
                         enc_layers=enc_layers, dec_layers=dec_layers, kl_weight=kl_weight,
                         img_scale=img_scale, grid_h=grid_h, grid_w=grid_w, aug_shift=aug_shift,
                         film=film, imagenet=imagenet, replan_every=replan_every,
                         grip_snap=grip_snap, grip_snap_gain=grip_snap_gain)


# ---------------------------------------------------------------------------
# Learning-rate decay without a change of train.py. train.py calls configure_optimizer(lr) once
# and then only optimizer.zero_grad() and optimizer.step(); so the optimizer counts its own steps.
class _CosineAdamW(torch.optim.AdamW):
    """AdamW that sets lr = base lr of the group * f(t) before each step, with
    f(t) = floor + (1 - floor) * 0.5 * (1 + cos(pi * min(t / total_steps, 1))) and t = number of steps done.
    No warm-up. After total_steps the lr stays at floor * base lr."""

    def __init__(self, params, total_steps, floor=0.05, **kwargs):
        super().__init__(params, **kwargs)
        self.sched_total = max(int(total_steps), 1)
        self.sched_floor = float(floor)
        self.sched_t = 0
        for g in self.param_groups:
            g["base_lr"] = g["lr"]

    def sched_factor(self, t):
        return self.sched_floor + (1.0 - self.sched_floor) * 0.5 * (1.0 + math.cos(math.pi * min(t / self.sched_total, 1.0)))

    def step(self, closure=None):
        f = self.sched_factor(self.sched_t)
        for g in self.param_groups:
            g["lr"] = g["base_lr"] * f
        out = super().step(closure)
        self.sched_t += 1
        return out


def _cosine_optimizer(opt, default_steps, name):
    """Rebuild the AdamW of a parent class as _CosineAdamW with the same parameter groups and settings.
    The number of steps is the environment variable ACT_SCHED_STEPS if it is set, else default_steps."""
    steps = int(os.environ.get("ACT_SCHED_STEPS", default_steps))
    groups = [{"params": g["params"], "lr": g["lr"]} for g in opt.param_groups]
    d = opt.defaults
    print(f"{name}: cosine lr decay over {steps} steps to 0.05 of the base lr (no warm-up)")
    return _CosineAdamW(groups, steps, floor=0.05, lr=d["lr"], betas=d["betas"], eps=d["eps"], weight_decay=d["weight_decay"])


def _init_from_env(model):
    """Fine-tuning with the unchanged train.py. train.py always builds a new model and has no option that loads
    a checkpoint. If the environment variable ACT_INIT_FROM names a checkpoint folder (the folder that holds
    weights.safetensors), this function loads those weights into the model. configure_optimizer() calls it, and
    train.py is the only caller of configure_optimizer(), so evaluation never reads the variable.
    Without the variable the function does nothing.
    Example: ACT_INIT_FROM=team06/checkpoint ACT_SCHED_STEPS=<epochs * steps per epoch> python train.py
             --model <the model name in config.json> --data <new data> --epochs <n> --lr 1e-5"""
    path = os.environ.get("ACT_INIT_FROM")
    if not path:
        return
    from safetensors.torch import load_file
    state = load_file(os.path.join(path, "weights.safetensors"))
    model.load_state_dict(state, strict=True)
    print(f"ACT_INIT_FROM: loaded {len(state)} tensors from {path}; the training continues from these weights")


class ACTPlusD256Cos(ACTPlusD256):
    """act_plus_d256 (same network, loss and inference) trained with a cosine decay of the learning rate.
    sched_steps = optimizer steps of the whole training: 27 epochs * 13,405 steps (view rec5A, batch 32).
    For another view or epoch count set the environment variable ACT_SCHED_STEPS."""

    sched_steps = 27 * 13405

    def configure_optimizer(self, lr):
        _init_from_env(self)
        return _cosine_optimizer(super().configure_optimizer(lr), self.sched_steps, "act_plus_d256_cos")


def _photometric_aug(img, p_blur=0.3, p_erase=0.15, max_noise=0.04, max_rot_deg=3.0, max_scale=0.06,
                     max_hue=0.1, max_sat=0.4, max_gain=0.12, max_bc=0.15):
    """Train-time image augmentation for sim-to-real robustness (same ranges as the team's plan).
    img: (n, 3, h, w) float RGB in [0, 1]. Each sample gets its own random values.
    Colour: hue +-0.1 rad, saturation +-40 %, per-channel gain +-12 %, brightness and contrast +-15 %.
    Blur (3x3 Gaussian, p 0.3), Gaussian noise (sigma up to 0.04), random erasing (p 0.15).
    Geometry: rotation +-3 deg and scale +-6 % (the shift comes from ACTHiResAug._random_shift)."""
    n, _, h, w = img.shape
    dev, dt = img.device, img.dtype
    u = lambda *s: torch.rand(*s, device=dev, dtype=dt)
    # geometry: rotation and scale about the image centre, border pixels repeated
    ang = (u(n) * 2 - 1) * (max_rot_deg * math.pi / 180.0)
    sc = 1.0 + (u(n) * 2 - 1) * max_scale
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin * h / w, torch.zeros_like(cos)], -1),
                         torch.stack([sin * w / h, cos, torch.zeros_like(cos)], -1)], 1)
    grid = F.affine_grid(theta, img.shape, align_corners=False)
    img = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)
    # colour: hue rotation in YIQ space, then saturation, gain, contrast, brightness
    yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=dev, dtype=dt)
    rgb = torch.linalg.inv(yiq)
    h_ang = (u(n) * 2 - 1) * max_hue
    ch, sh = torch.cos(h_ang), torch.sin(h_ang)
    rot = torch.zeros(n, 3, 3, device=dev, dtype=dt)
    rot[:, 0, 0] = 1.0
    rot[:, 1, 1], rot[:, 1, 2], rot[:, 2, 1], rot[:, 2, 2] = ch, -sh, sh, ch
    sat = 1.0 + (u(n) * 2 - 1) * max_sat
    rot[:, 1:, 1:] *= sat.view(n, 1, 1)                              # saturation scales the I and Q channels
    m = rgb.unsqueeze(0) @ rot @ yiq.unsqueeze(0)                   # (n, 3, 3)
    img = torch.einsum("nij,njhw->nihw", m, img)
    img = img * (1.0 + (u(n, 3, 1, 1) * 2 - 1) * max_gain)
    mean = img.mean(dim=(1, 2, 3), keepdim=True)
    img = (img - mean) * (1.0 + (u(n, 1, 1, 1) * 2 - 1) * max_bc) + mean
    img = img * (1.0 + (u(n, 1, 1, 1) * 2 - 1) * max_bc)
    # blur on a random subset
    k = torch.tensor([1.0, 2.0, 1.0], device=dev, dtype=dt)
    k = (k[:, None] * k[None, :] / 16.0).expand(3, 1, 3, 3)
    blurred = F.conv2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), k, groups=3)
    img = torch.where((u(n, 1, 1, 1) < p_blur), blurred, img)
    # noise
    img = img + torch.randn_like(img) * (u(n, 1, 1, 1) * max_noise)
    # random erasing: one rectangle of 2-15 % of the area, random flat colour
    er = u(n) < p_erase
    if bool(er.any()):
        area = (0.02 + u(n) * 0.13) * h * w
        asp = torch.exp((u(n) * 2 - 1) * math.log(3.0))
        eh = (area * asp).sqrt().clamp(1, h).long()
        ew = (area / asp).sqrt().clamp(1, w).long()
        y0 = (u(n) * (h - eh + 1).to(dt)).long()
        x0 = (u(n) * (w - ew + 1).to(dt)).long()
        ys = torch.arange(h, device=dev).view(1, h, 1)
        xs = torch.arange(w, device=dev).view(1, 1, w)
        box = ((ys >= y0.view(n, 1, 1)) & (ys < (y0 + eh).view(n, 1, 1)) &
               (xs >= x0.view(n, 1, 1)) & (xs < (x0 + ew).view(n, 1, 1)) & er.view(n, 1, 1))
        img = torch.where(box.unsqueeze(1), u(n, 3, 1, 1).expand_as(img), img)
    return img.clamp(0.0, 1.0)


@register_model("act_plus_d256_cos_rob2")
class ACTPlusD256CosRob2(ACTPlusD256Cos):
    """act_plus_d256_cos_rob with wider colour ranges for real cameras: hue +-0.2 rad, saturation +-50 %,
    per-channel gain +-20 %, brightness and contrast +-40 % (blur, noise, erasing and geometry as in rob).
    Reason: rob drops to 439/500 under brightness x0.5 + hue 0.15 (outside its training range). Same network and inference."""

    def compute_loss(self, batch):
        if self.training:
            kw = dict(max_hue=0.2, max_sat=0.5, max_gain=0.2, max_bc=0.4)
            batch = dict(batch, front=_photometric_aug(batch["front"], **kw), wrist=_photometric_aug(batch["wrist"], **kw))
        return super().compute_loss(batch)

    sched_steps = 524000   # stage 1: 27 epochs x 19,407 steps (rounded), batch 32


def _distractor_aug(img, p=0.5, max_n=3, size=(8, 30)):
    """Train-time augmentation: paste small flat-colour shapes that look like extra objects on the table.
    img: (n, 3, h, w) float RGB in [0, 1]. With probability p a sample gets 1 to max_n shapes (box or ellipse),
    each side between size[0] and size[1] pixels (for a 240-pixel-high image), at a random position.
    Colours: grey levels (40 %) or blue-to-purple tones (60 %); never red, yellow or green, which are the task colours.
    Reason: with 3 unknown objects on the table the rob2 policy drops from 99.5 % to 84-91 % (teammate's robustness test)."""
    n, _, h, w = img.shape
    dev, dt = img.device, img.dtype
    u = lambda *s: torch.rand(*s, device=dev, dtype=dt)
    on = u(n) < p
    if not bool(on.any()):
        return img
    count = torch.randint(1, max_n + 1, (n,), device=dev)
    k = h / 240.0
    ys = torch.arange(h, device=dev, dtype=dt).view(1, h, 1)
    xs = torch.arange(w, device=dev, dtype=dt).view(1, 1, w)
    for i in range(max_n):
        act = on & (count > i)
        eh = (size[0] + u(n) * (size[1] - size[0])) * k
        ew = (size[0] + u(n) * (size[1] - size[0])) * k
        cy = (u(n) * h).view(n, 1, 1)
        cx = (u(n) * w).view(n, 1, 1)
        dy = (ys - cy).abs() / (eh.view(n, 1, 1) / 2)
        dx = (xs - cx).abs() / (ew.view(n, 1, 1) / 2)
        box = (dy <= 1) & (dx <= 1)
        ell = (dy * dy + dx * dx) <= 1
        mask = torch.where((u(n) < 0.5).view(n, 1, 1), box, ell) & act.view(n, 1, 1)
        v = 0.05 + u(n) * 0.9
        grey = torch.stack([v, v, v], -1)
        blue = torch.stack([v * u(n) * 0.75, v * u(n) * 0.5, v], -1)        # blue is the largest channel
        col = torch.where((u(n) < 0.4).view(n, 1), grey, blue).view(n, 3, 1, 1)
        shade = 1.0 + (u(n, 1, 1, 1) * 2 - 1) * 0.15 * (2 * ys.view(1, 1, h, 1) / h - 1)   # light top-to-bottom gradient
        img = torch.where(mask.unsqueeze(1), (col * shade).expand_as(img), img)
    return img.clamp(0.0, 1.0)


def _keystone_aug(img, max_p=0.05):
    """Train-time augmentation: a small random projective (keystone) warp about the image centre, border pixels repeated.
    It imitates a small change of the camera direction (max_p 0.05 is about +-5 degrees for the front camera).
    Reason: a front camera moved by 5 cm lowers the rob2 policy from 99.5 % to 84-90 % (teammate's robustness test)."""
    n = img.shape[0]
    dev, dt = img.device, img.dtype
    eye = torch.eye(2, 3, device=dev, dtype=dt).unsqueeze(0).expand(n, 2, 3)
    grid = F.affine_grid(eye, img.shape, align_corners=False)                # (n, h, w, 2), x and y in [-1, 1]
    pk = (torch.rand(n, 2, device=dev, dtype=dt) * 2 - 1) * max_p
    den = 1.0 + pk[:, 0].view(n, 1, 1) * grid[..., 0] + pk[:, 1].view(n, 1, 1) * grid[..., 1]
    return F.grid_sample(img, grid / den.unsqueeze(-1), mode="bilinear", padding_mode="border", align_corners=False)


class ACTPlusD256CosRob3(ACTPlusD256Cos):
    """act_plus_d256_cos_rob2 plus pasted distractor shapes (_distractor_aug) in both camera images, in training only.
    Reason: the rob2 policy is weak when unknown objects are on the table. Same network, parameters, loss and inference."""

    keystone = 0.0

    def compute_loss(self, batch):
        if self.training:
            kw = dict(max_hue=0.2, max_sat=0.5, max_gain=0.2, max_bc=0.4)
            front = _distractor_aug(batch["front"])
            wrist = _distractor_aug(batch["wrist"], size=(14, 56))
            if self.keystone > 0:
                front = _keystone_aug(front, self.keystone)
            batch = dict(batch, front=_photometric_aug(front, **kw), wrist=_photometric_aug(wrist, **kw))
        return super().compute_loss(batch)


@register_model("act_plus_d256_cos_rob3g")
class ACTPlusD256CosRob3G(ACTPlusD256CosRob3):
    """act_plus_d256_cos_rob3 plus a small projective warp of the front image (_keystone_aug, max_p 0.05), in training only.
    Reason: the rob2 policy is weak when the front camera moves by 5 cm. Same network, parameters, loss and inference."""

    keystone = 0.05
    sched_steps = 137732   # last training stage (fine-tuning): epochs x steps per epoch, batch 32
