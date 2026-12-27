"""Model definitions for E0, E1, E2, E3, E4-FL, and E4 (ANML-DeBERTa).

Supports two explicit definitions of E3 for complete experimental transparency:
- ``E3`` (default cumulative): E2 (multi-layer fusion + learned global layer
  weights) trained with class-weighted label-smoothed cross-entropy, isolating
  residual refinement + final-layer concatenation as the delta to E4.
- ``E3_noncum``: E0 (baseline final-layer DeBERTa) trained with class-weighted
  label-smoothed cross-entropy, matching a literal non-cumulative reading.
- ``E4-FL`` (alias ``FL``): Final-layer-only architectural control using layer 12
  only (no layers 8 or 10, no multi-layer fusion, no global gates) with
  LayerProjection, TokenAttentionPooling, ResidualRefinementBlock, 2-hidden-layer
  ClassificationHead, and class-weighted label-smoothed training.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

SELECTED_LAYERS_DEFAULT = (8, 10, 12)
BASELINE_MODEL_MAP = {
    "BERT": "bert-base-uncased",
    "DistilBERT": "distilbert-base-uncased",
    "RoBERTa": "roberta-base",
    "PubMedBERT": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
}
CLS_ONLY_VARIANTS = ("E0", "E3_noncum", "BERT", "DistilBERT", "RoBERTa", "PubMedBERT")
VALID_VARIANTS = (
    "E0", "E1", "E2", "E3", "E3_noncum",
    "E3_CW_only", "E3_LS_only",
    "E4-FL", "E4_CW_only", "E4_LS_only", "E4_plain_CE", "E4",
    "BERT", "DistilBERT", "RoBERTa", "PubMedBERT", "ScalarMix",
)


class LayerProjection(nn.Module):
    """Per-layer linear projection with GELU activation and LayerNorm."""

    def __init__(self, hidden_size: int = 768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TokenAttentionPooling(nn.Module):
    """Masked token-level attention pooling (768 -> 192 -> 1 with Tanh)."""

    def __init__(self, hidden_size: int = 768, attn_dim: int = 192):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(hidden_size, attn_dim),
            nn.Tanh(),
            nn.Linear(attn_dim, 1),
        )

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        scores = self.scorer(hidden_states).squeeze(-1)  # (B, T)
        scores = scores.masked_fill(attention_mask == 0, -1e9)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # (B, T, 1)
        return torch.sum(hidden_states * weights, dim=1)  # (B, H)


class ResidualRefinementBlock(nn.Module):
    """Two-layer residual MLP (768 -> 768 -> 768) with GELU and dropout."""

    def __init__(self, hidden_size: int = 768, dropout: float = 0.15):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.drop(self.act(self.fc1(x))))


class ClassificationHead(nn.Module):
    """Two-hidden-layer MLP head (in_dim -> 768 -> 384 -> num_classes)."""

    def __init__(
        self, in_dim: int, num_classes: int = 3, dropout: float = 0.15
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 768),
            nn.GELU(),
            nn.LayerNorm(768),
            nn.Dropout(dropout),
            nn.Linear(768, 384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ANMLDeBERTaClassifier(nn.Module):
    """Unified classifier supporting E0, E1, E2, E3, E3_noncum, FL, and E4."""

    def __init__(
        self,
        variant: str = "E4",
        model_name: str = "microsoft/deberta-v3-base",
        selected_layers: Tuple[int, ...] = SELECTED_LAYERS_DEFAULT,
        num_classes: int = 3,
        dropout: float = 0.15,
        config_override=None,
    ):
        super().__init__()
        if variant == "FL":
            variant = "E4-FL"
        if variant not in VALID_VARIANTS:
            raise ValueError(f"Unknown variant '{variant}'. Valid: {VALID_VARIANTS}")

        self.variant = variant
        if variant in BASELINE_MODEL_MAP and model_name == "microsoft/deberta-v3-base":
            model_name = BASELINE_MODEL_MAP[variant]
        self.model_name = model_name
        self.selected_layers = tuple(selected_layers)
        self.num_classes = num_classes

        if config_override is not None:
            self.config = config_override
            self.config.output_hidden_states = True
            self.encoder = AutoModel.from_config(self.config)
        else:
            self.config = AutoConfig.from_pretrained(
                model_name, output_hidden_states=True
            )
            self.encoder = AutoModel.from_pretrained(model_name, config=self.config)

        if variant == "ScalarMix":
            self.selected_layers = tuple(range(1, self.config.num_hidden_layers + 1))

        h = self.config.hidden_size

        if variant in CLS_ONLY_VARIANTS:
            # Standard baseline: final-layer [CLS]/<s> representation + linear classifier
            self.baseline_drop = nn.Dropout(dropout)
            self.classifier = nn.Linear(h, num_classes)
        elif variant == "ScalarMix":
            # Peters et al. (2018) ELMo-style scalar mix over all 12 encoder layers
            n_layers = len(self.selected_layers)
            self.scalar_logits = nn.Parameter(torch.zeros(n_layers))
            self.scalar_gamma = nn.Parameter(torch.ones(1))
            self.baseline_drop = nn.Dropout(dropout)
            self.classifier = nn.Linear(h, num_classes)
        elif variant == "E4-FL":
            # Fair final-layer-only control: layer 12 only + projection + attention
            # pooling + residual block + 2-hidden-layer classification head
            self.fl_proj = LayerProjection(h)
            self.fl_attn = TokenAttentionPooling(h, attn_dim=192)
            self.residual_block = ResidualRefinementBlock(h, dropout=dropout)
            self.post_norm = nn.LayerNorm(h)
            self.classifier = ClassificationHead(h, num_classes=num_classes, dropout=dropout)
        else:
            # Multi-layer pathway (E1, E2, E3, E3_CW_only, E3_LS_only, E4_CW_only, E4_LS_only, E4)
            n_layers = len(self.selected_layers)
            self.layer_projs = nn.ModuleList(
                [LayerProjection(h) for _ in range(n_layers)]
            )
            self.layer_attns = nn.ModuleList(
                [TokenAttentionPooling(h, attn_dim=192) for _ in range(n_layers)]
            )
            if variant in ("E2", "E3", "E3_CW_only", "E3_LS_only", "E4", "E4_CW_only", "E4_LS_only", "E4_plain_CE"):
                # Global dataset-level scalar gates initialized uniformly (1/n)
                self.layer_gates = nn.Parameter(torch.zeros(n_layers))
            self.fusion_norm = nn.LayerNorm(h)

            if variant in ("E4", "E4_CW_only", "E4_LS_only", "E4_plain_CE"):
                self.residual_block = ResidualRefinementBlock(h, dropout=dropout)
                self.final_attn = TokenAttentionPooling(h, attn_dim=192)
                self.concat_norm = nn.LayerNorm(2 * h)
                self.classifier = ClassificationHead(
                    2 * h, num_classes=num_classes, dropout=dropout
                )
            else:
                # E1, E2, E3: fused 768-d representation directly into head
                self.classifier = ClassificationHead(
                    h, num_classes=num_classes, dropout=dropout
                )

    def get_layer_weights(self) -> Optional[List[float]]:
        """Return softmax-normalized global layer weights if applicable."""
        if self.variant in ("E2", "E3", "E3_CW_only", "E3_LS_only", "E4", "E4_CW_only", "E4_LS_only", "E4_plain_CE"):
            with torch.no_grad():
                w = torch.softmax(self.layer_gates, dim=0)
            return [float(x) for x in w.cpu().tolist()]
        if self.variant == "ScalarMix":
            with torch.no_grad():
                w = torch.softmax(self.scalar_logits, dim=0)
            return [float(x) for x in w.cpu().tolist()]
        if self.variant == "E1":
            n = len(self.selected_layers)
            return [1.0 / n] * n
        return None

    def parameter_groups(
        self, encoder_lr: float = 5e-6, head_lr: float = 1.5e-5, weight_decay: float = 0.01
    ) -> List[Dict]:
        """Split backbone and ANML/head parameters with differential LRs."""
        no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
        groups = []
        for prefix, mod in [("encoder", self.encoder)]:
            decay_p, nodecay_p = [], []
            for n, p in mod.named_parameters():
                if not p.requires_grad:
                    continue
                if any(nd in n for nd in no_decay):
                    nodecay_p.append(p)
                else:
                    decay_p.append(p)
            if decay_p:
                groups.append({"params": decay_p, "lr": encoder_lr, "weight_decay": weight_decay})
            if nodecay_p:
                groups.append({"params": nodecay_p, "lr": encoder_lr, "weight_decay": 0.0})

        head_decay, head_nodecay = [], []
        for n, p in self.named_parameters():
            if n.startswith("encoder.") or not p.requires_grad:
                continue
            if any(nd in n for nd in no_decay) or n in ("layer_gates", "scalar_logits", "scalar_gamma"):
                head_nodecay.append(p)
            else:
                head_decay.append(p)
        if head_decay:
            groups.append({"params": head_decay, "lr": head_lr, "weight_decay": weight_decay})
        if head_nodecay:
            groups.append({"params": head_nodecay, "lr": head_lr, "weight_decay": 0.0})
        return groups

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.hidden_states  # tuple of length 13: [emb, L1..L12]

        if self.variant in CLS_ONLY_VARIANTS:
            cls_vec = hidden_states[-1][:, 0, :]
            return self.classifier(self.baseline_drop(cls_vec))

        if self.variant == "ScalarMix":
            cls_layers = torch.stack(
                [hidden_states[k][:, 0, :] for k in self.selected_layers], dim=0
            )  # (12, B, H)
            weights = torch.softmax(self.scalar_logits, dim=0).view(-1, 1, 1)
            mixed_cls = self.scalar_gamma * torch.sum(cls_layers * weights, dim=0)
            return self.classifier(self.baseline_drop(mixed_cls))

        if self.variant == "E4-FL":
            last_h = self.fl_proj(hidden_states[-1])
            pooled = self.fl_attn(last_h, attention_mask)
            refined = self.post_norm(self.residual_block(pooled))
            return self.classifier(refined)

        # Multi-layer pathway (E1, E2, E3, E4)
        pooled_layers = []
        for idx, layer_num in enumerate(self.selected_layers):
            proj = self.layer_projs[idx](hidden_states[layer_num])
            pooled = self.layer_attns[idx](proj, attention_mask)
            pooled_layers.append(pooled)
        stacked = torch.stack(pooled_layers, dim=0)  # (L, B, H)

        if self.variant == "E1":
            weights = torch.full(
                (len(self.selected_layers), 1, 1),
                1.0 / len(self.selected_layers),
                device=stacked.device,
                dtype=stacked.dtype,
            )
        else:
            weights = torch.softmax(self.layer_gates, dim=0).view(-1, 1, 1)

        fused = self.fusion_norm(torch.sum(stacked * weights, dim=0))

        if self.variant not in ("E4", "E4_CW_only", "E4_LS_only", "E4_plain_CE"):
            return self.classifier(fused)

        refined = self.residual_block(fused)
        final_pooled = self.final_attn(hidden_states[-1], attention_mask)
        concat = self.concat_norm(torch.cat([refined, final_pooled], dim=-1))
        return self.classifier(concat)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total, encoder, and head parameter counts."""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    enc = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder."))
    return {"total": total, "encoder": enc, "head": total - enc}
