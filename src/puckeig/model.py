"""DeepSets predictor with additive context pooling.

B = batch size, L = padded context length, K = number of outcome bins.
The training loop supplies raw physical units and expects raw logits.
A single forward path serves supervised fitting and imagined interactions.
"""

import torch
from torch import nn


class MonolithicWorldModel(nn.Module):
    def __init__(self, bins=400):
        super().__init__()
        self.bins = bins
        self.h_empty = nn.Parameter(torch.zeros(64))
        self.encoder = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64))
        self.projection = nn.Linear(65, 8)
        self.predictor = nn.Sequential(nn.Linear(11, 64), nn.ReLU(), nn.Linear(64, self.bins))

    def encode(self, observations):
        """[B,L,3] (angle, sigma, y) -> [B,L,64] independent embeddings.

        Padding rows contain zeros, including sigma. Keep these finite even
        though pool() will mask them. Use degrees consistently at the API.
        """
        degs, sigma, y = observations.unbind(-1)
        sin_t, cos_t = torch.sin(torch.deg2rad(degs)), torch.cos(torch.deg2rad(degs))
        sigma_norm = sigma / 5
        y_norm = y / 100

        obs = torch.stack([sin_t, cos_t, sigma_norm, y_norm], dim=-1)

        return self.encoder(obs)

    def pool(self, context, mask):
        """Return (sum_h [B,64], count [B,1]) given a boolean [B,L] mask.

        Keep an empty sum equal to zero. Apply the learned empty embedding
        only in the readout so the first addition to a cache is valid.
        """
        embeddings = self.encode(context) * mask[:, :, None]
        sum_h = embeddings.sum(axis=1)
        count = mask.sum(axis=(1), keepdim=True)

        return sum_h, count

    def predict_from_pooled(self, sum_h, count, query):
        """[B,64], [B,1], [B,2] -> [B,K] logits, including empty contexts.

        How should two identical observations differ from one? What should
        happen if observations are reordered? See tests/test_predictor.py.
        """

        sum_h_with_empty = torch.where(count == 0, self.h_empty, sum_h)  # B,64
        log_count = torch.log(count + 1)  # B, 1
        joint = torch.cat((sum_h_with_empty, log_count), 1)  # B, 65
        proj = self.projection(joint)
        radians = torch.deg2rad(query[:, 0])
        sin_t, cos_t, sigma = torch.sin(radians), torch.cos(radians), query[:, 1] / 5
        transformed_query = torch.stack([sin_t, cos_t, sigma], dim=-1)
        with_query = torch.cat((proj, transformed_query), 1)
        prediction = self.predictor(with_query)
        return prediction

    def forward(self, context, mask, query):
        return self.predict_from_pooled(*self.pool(context, mask), query)

    def extend(self, cache, rows):
        """Append one observation per hypothetical branch without mutating c.

        Broadcasting lets many outcomes [B,3] share one cached context.
        This is valid specifically because the cache stores an additive sum.
        """
        total, count = cache
        extra = self.encode(rows[:, None, :]).squeeze(1)
        return total + extra, (count + 1).expand(len(rows), 1)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
