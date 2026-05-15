#!/usr/bin/env python3
"""
utils/nuplan/encoder_model.py
------------------------------
ScenarioEncoder model definition — kept here in utils/ so it can be imported
by both train_encoder.py and 4_baselines.py without hitting any system-level
`scripts` package that may exist in the environment.
"""

import torch
import torch.nn as nn


class ScenarioEncoder(nn.Module):
    """
    Bottleneck autoencoder for nuplan scenario embeddings.

    Encoder:  d_in → 256 → 64 → latent_dim
    Decoder:  latent_dim → 64 → 256 → d_in
    """

    def __init__(self, input_dim: int, latent_dim: int = 12):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Linear(256, 64),        nn.BatchNorm1d(64),  nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),  nn.ReLU(),
            nn.Linear(64, 256),         nn.ReLU(),
            nn.Linear(256, input_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple:
        z     = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z