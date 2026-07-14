"""
model.py
Three model variants are defined here on purpose — not just the final
one — so train.py can run a proper ABLATION STUDY (Plain LSTM vs
LSTM+Attention vs the proposed RATC-LSTM), which is what turns this from
"applying a known architecture" into a research-style comparison, per
the guidance:

  "Conducting ablation studies (LSTM vs. LSTM + modified attention)... "

--------------------------------------------------------------------
1. PlainLSTM              — bidirectional LSTM, no attention at all.
2. LSTMAttention           — bidirectional LSTM + standard additive
                              (Bahdanau-style) attention. This is the
                              "well-established" baseline the report
                              feedback referred to.
3. RATCLSTM (PROPOSED)     — Risk-Aware Temporally Constrained
                              Attention LSTM. Extends (2) by injecting
                              two domain-driven terms into the attention
                              energy before the softmax:

        e_t = v^T tanh(W h_t + b)          <- standard learned term
              + alpha * hazard_t           <- risk-aware term
              + beta  * recency_t          <- temporal-constraint term

      where:
        hazard_t   = domain hazard-intensity signal for day t
                      (cumulative rainfall / soil-moisture proxy / flood
                      flag — see feature_engineering.hazard_intensity_series)
        recency_t  = exp(-gamma * (T-1-t)), gamma > 0 learnable
                      (softplus-parameterised so it stays positive) —
                      structurally biases attention toward more recent
                      days, matching the domain prior that disaster
                      precursors are usually the last few days before
                      an event, not a random day 25 days back.
        alpha, beta = learnable scalar gates — the network itself learns
                      how much to trust the domain terms vs. the purely
                      data-driven term, rather than these being fixed by
                      hand.

      This embeds domain-driven risk dynamics directly into the
      attention computation (not just as an extra input feature),
      which is the algorithmic novelty claimed for RATC-LSTM.
--------------------------------------------------------------------
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------
# Shared bidirectional LSTM encoder
# ---------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, num_features, hidden_dim=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )

    def forward(self, x):
        out, (h_n, _) = self.lstm(x)  # out: (batch, seq_len, hidden_dim*2)
        return out, h_n


# ---------------------------------------------------------------------
# 1. Plain LSTM baseline — no attention, uses final hidden state
# ---------------------------------------------------------------------
class PlainLSTM(nn.Module):
    def __init__(self, num_features=10, hidden_dim=128, num_layers=2,
                 num_classes=5, dropout=0.3):
        super().__init__()
        self.encoder = Encoder(num_features, hidden_dim, num_layers, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, hazard=None):
        out, h_n = self.encoder(x)
        # concat final forward + backward hidden state
        last = torch.cat([h_n[-2], h_n[-1]], dim=1)  # (batch, hidden_dim*2)
        logits = self.classifier(last)
        dummy_weights = torch.zeros(x.size(0), x.size(1), device=x.device)
        return logits, dummy_weights


# ---------------------------------------------------------------------
# 2. Standard additive attention (Bahdanau-style) — the literature baseline
# ---------------------------------------------------------------------
class AdditiveAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, h):
        # h: (batch, seq_len, hidden_dim)
        energy = torch.tanh(self.W(h))
        scores = self.v(energy).squeeze(-1)          # (batch, seq_len)
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), h).squeeze(1)
        return context, weights


class LSTMAttention(nn.Module):
    """Baseline: BiLSTM + standard attention, no domain terms."""

    def __init__(self, num_features=10, hidden_dim=128, num_layers=2,
                 num_classes=5, dropout=0.3):
        super().__init__()
        self.encoder = Encoder(num_features, hidden_dim, num_layers, dropout)
        self.attention = AdditiveAttention(hidden_dim * 2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, hazard=None):
        out, _ = self.encoder(x)
        context, weights = self.attention(out)
        logits = self.classifier(context)
        return logits, weights


# ---------------------------------------------------------------------
# 3. RATC-LSTM (PROPOSED) — Risk-Aware Temporally Constrained Attention
# ---------------------------------------------------------------------
class RATCAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)
        # learnable gates — network decides how much to trust each term
        self.alpha = nn.Parameter(torch.tensor(1.0))   # hazard-term gate
        self.beta = nn.Parameter(torch.tensor(1.0))    # recency-term gate
        self.raw_gamma = nn.Parameter(torch.tensor(0.0))  # -> softplus for recency decay rate

    def forward(self, h, hazard):
        """
        h:      (batch, seq_len, hidden_dim)  — LSTM encoder outputs
        hazard: (batch, seq_len)              — domain hazard-intensity signal in [0,1]
        """
        batch, seq_len, _ = h.shape
        device = h.device

        # (a) standard learned term
        learned_energy = self.v(torch.tanh(self.W(h))).squeeze(-1)  # (batch, seq_len)

        # (b) risk-aware term — directly injects domain hazard signal
        hazard_term = self.alpha * hazard  # (batch, seq_len)

        # (c) temporal-constraint term — recency bias, gamma kept positive via softplus
        gamma = torch.nn.functional.softplus(self.raw_gamma) + 1e-3
        t_idx = torch.arange(seq_len, device=device, dtype=torch.float32)
        recency = torch.exp(-gamma * (seq_len - 1 - t_idx))  # (seq_len,) most-recent day -> 1.0
        recency_term = self.beta * recency.unsqueeze(0).expand(batch, -1)  # (batch, seq_len)

        energy = learned_energy + hazard_term + recency_term
        weights = torch.softmax(energy, dim=1)  # (batch, seq_len)
        context = torch.bmm(weights.unsqueeze(1), h).squeeze(1)
        return context, weights


class RATCLSTM(nn.Module):
    """Proposed model: BiLSTM encoder + Risk-Aware Temporally
    Constrained Attention. See module docstring for the full formulation."""

    def __init__(self, num_features=10, hidden_dim=128, num_layers=2,
                 num_classes=5, dropout=0.3):
        super().__init__()
        self.encoder = Encoder(num_features, hidden_dim, num_layers, dropout)
        self.attention = RATCAttention(hidden_dim * 2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, hazard):
        out, _ = self.encoder(x)
        context, weights = self.attention(out, hazard)
        logits = self.classifier(context)
        return logits, weights


MODEL_REGISTRY = {
    "plain_lstm": PlainLSTM,
    "lstm_attention": LSTMAttention,
    "ratc_lstm": RATCLSTM,
}


if __name__ == "__main__":
    batch, seq_len, feats = 8, 30, 10
    x = torch.randn(batch, seq_len, feats)
    hazard = torch.rand(batch, seq_len)

    for name, cls in MODEL_REGISTRY.items():
        model = cls(num_features=feats, num_classes=5)
        logits, weights = model(x, hazard)
        print(f"{name:15s} logits={tuple(logits.shape)} weights={tuple(weights.shape)}")
