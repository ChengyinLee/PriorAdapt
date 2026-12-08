"""mmFormer-style multimodal transformer bottleneck fusion adapted for the
(image, prior) adaptive-prior setting.

The original mmFormer [Zhang et al., MICCAI 2022] tackles incomplete multimodal
brain-tumor segmentation by stacking, at the deepest encoder scale:

  1. an *intra-modal* transformer per modality (self-attention over each
     modality's token grid), and
  2. an *inter-modal* transformer on the concatenated token sequence of all
     modalities, with a learned mask that zeros tokens of absent modalities.

The official 4-modality (FLAIR/T1ce/T1/T2) implementation is at
https://github.com/YaoZhang93/mmFormer (Apache-2.0).

This adapter retains mmFormer's core design intent (per-modality intra
transformer + masked inter-modal transformer) and adapts it to our setting:

* **Two modalities.** Modality 0 = current image, modality 1 = mask prior.
* **Backbone reuse.** The image encoder is the standard nnU-Net image encoder
  and the prior encoder is the ``~C/4``-width pattern used by BDE/DRG/RFNet/DW.
  We do *not* re-implement the BraTS encoder.
* **Token grid.** Tokens are derived by flattening the spatial dimensions of
  the bottleneck feature map. Token count and embedding dim therefore adapt to
  whatever ``3d_fullres`` plan the dataset uses; no patch-size assumption.
* **Modality embedding.** A learnable per-modality embedding is added to all
  tokens of that modality before the inter-modal transformer; we drop
  positional embeddings to keep the block resolution-invariant.
* **Presence-gated absent prior.** Prior tokens are multiplied by the per-volume
  presence indicator ``m`` before the inter-modal transformer (mmFormer's
  MaskModal trick). The prior projection is zero-initialised and the final
  residual projection is zero-initialised, so at ``t = 0`` the block is a no-op
  on the image bottleneck and the network reduces exactly to image-only
  nnU-Net under ``m = 0``.

We deliberately do *not* include mmFormer's per-modality auxiliary decoders or
the prior-aware multi-scale fusion that mmFormer adds at every decoder
resolution; this keeps the matched-budget comparison at one bottleneck-fusion
mechanism and one decoder path, parallel to RFNet/DW/HeMIS.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.prioradapt.common import prior_presence_mask


class TransformerLayer(nn.Module):
    """Pre-norm self-attention + feed-forward residual block."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x


class MMFormerFusion(nn.Module):
    """Bottleneck-only mmFormer-style fusion for two modalities.

    The block is structured as: per-modality 1x1x1 conv to ``embed_dim`` ->
    intra-modal transformer per modality -> masking of absent prior tokens ->
    inter-modal transformer over concatenated tokens -> 1x1x1 conv back to
    image channels -> residual add onto the image bottleneck. Init guarantees
    the block is the image-only identity at step 0.
    """

    def __init__(
        self,
        image_channels: int,
        prior_channels: int,
        embed_dim: int = 256,
        num_heads: int = 4,
        intra_depth: int = 1,
        inter_depth: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        # Project both modalities to a shared embed dim.
        self.image_to_embed = nn.Conv3d(image_channels, embed_dim, kernel_size=1, bias=True)
        self.prior_to_embed = nn.Conv3d(prior_channels, embed_dim, kernel_size=1, bias=True)
        # Zero-init the prior projection so absent / early-train priors contribute zero.
        nn.init.zeros_(self.prior_to_embed.weight)
        nn.init.zeros_(self.prior_to_embed.bias)
        # Modality embeddings (added pre inter-modal attention; intra-modal sees zero).
        self.image_modality_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.prior_modality_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.image_modality_embed, std=0.02)
        nn.init.trunc_normal_(self.prior_modality_embed, std=0.02)
        # Intra-modal transformer (one per modality).
        self.image_intra = nn.Sequential(*[
            TransformerLayer(embed_dim, num_heads, dropout=dropout) for _ in range(intra_depth)
        ])
        self.prior_intra = nn.Sequential(*[
            TransformerLayer(embed_dim, num_heads, dropout=dropout) for _ in range(intra_depth)
        ])
        # Inter-modal transformer over concatenated tokens.
        self.inter_modal = nn.Sequential(*[
            TransformerLayer(embed_dim, num_heads, dropout=dropout) for _ in range(inter_depth)
        ])
        # Residual projection back to image channels.
        # We concat the post-inter tokens for both modalities (2*embed_dim) and
        # project back; zero-init so the block is the image-only identity at t=0.
        self.embed_to_image = nn.Conv3d(2 * embed_dim, image_channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.embed_to_image.weight)
        nn.init.zeros_(self.embed_to_image.bias)

    @staticmethod
    def _tokenize(x: torch.Tensor) -> torch.Tensor:
        # [B, C, D, H, W] -> [B, N, C] with N = D * H * W
        return x.flatten(2).transpose(1, 2).contiguous()

    @staticmethod
    def _untokenize(tokens: torch.Tensor, spatial_shape) -> torch.Tensor:
        # [B, N, C] -> [B, C, D, H, W]
        b, _, c = tokens.shape
        return tokens.transpose(1, 2).contiguous().view(b, c, *spatial_shape)

    def forward(
        self,
        image_feat: torch.Tensor,
        prior_feat: torch.Tensor,
        presence: torch.Tensor,
    ) -> torch.Tensor:
        spatial = image_feat.shape[2:]
        # Project to embed dim. Prior projection is zero-initialised => zero at init.
        img_emb = self.image_to_embed(image_feat)
        pri_emb = self.prior_to_embed(prior_feat)
        # Gate prior embedding by per-volume presence (m in {0,1}).
        pri_emb = pri_emb * presence
        # Tokenize.
        img_tokens = self._tokenize(img_emb)  # [B, N, E]
        pri_tokens = self._tokenize(pri_emb)  # [B, N, E]
        # Intra-modal transformers (no positional embedding; spatial structure
        # is already encoded by the encoder hierarchy).
        img_tokens = self.image_intra(img_tokens)
        pri_tokens = self.prior_intra(pri_tokens)
        # Add modality embeddings; gate prior tokens again so absent priors do
        # not inject a learned constant via the modality embedding.
        m_flat = presence.view(-1, 1, 1)  # [B, 1, 1]
        img_tokens = img_tokens + self.image_modality_embed
        pri_tokens = (pri_tokens + self.prior_modality_embed) * m_flat
        # Inter-modal transformer over concatenated tokens.
        cat_tokens = torch.cat((img_tokens, pri_tokens), dim=1)  # [B, 2N, E]
        cat_tokens = self.inter_modal(cat_tokens)
        # Split back into modality halves.
        n_tokens = img_tokens.shape[1]
        img_out_tokens = cat_tokens[:, :n_tokens]
        pri_out_tokens = cat_tokens[:, n_tokens:] * m_flat
        # Untokenize and project back to image channels.
        img_out = self._untokenize(img_out_tokens, spatial)
        pri_out = self._untokenize(pri_out_tokens, spatial)
        residual = self.embed_to_image(torch.cat((img_out, pri_out), dim=1))
        return image_feat + residual


class MMFormerAdapter(nn.Module):
    """Two-encoder UNet with mmFormer-style transformer fusion at the bottleneck."""

    def __init__(
        self,
        main_backbone: nn.Module,
        prior_encoder: nn.Module,
        embed_dim: int = 256,
        num_heads: int = 4,
        intra_depth: int = 1,
        inter_depth: int = 1,
    ) -> None:
        super().__init__()
        self.backbone = main_backbone
        self.encoder = main_backbone.encoder
        self.decoder = main_backbone.decoder
        self.prior_encoder = prior_encoder
        bottleneck_image = int(self.encoder.output_channels[-1])
        bottleneck_prior = int(self.prior_encoder.output_channels[-1])
        self.fusion = MMFormerFusion(
            bottleneck_image,
            bottleneck_prior,
            embed_dim=embed_dim,
            num_heads=num_heads,
            intra_depth=intra_depth,
            inter_depth=inter_depth,
        )

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        image = x[:, :1]
        prior = x[:, 1:]
        presence = prior_presence_mask(prior).to(dtype=image.dtype)

        main_skips = self.encoder(image)
        prior_skips = self.prior_encoder(prior)

        fused_skips = list(main_skips)
        fused_skips[-1] = self.fusion(main_skips[-1], prior_skips[-1], presence)

        seg = self.decoder(fused_skips)
        if return_aux:
            return seg, {"presence": presence}
        return seg

    def compute_conv_feature_map_size(self, input_size):
        return self.backbone.compute_conv_feature_map_size(input_size)
