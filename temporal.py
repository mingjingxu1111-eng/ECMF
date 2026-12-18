import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Temporal(nn.Module):
    def __init__(self, ids):
        super().__init__()
        source = [0, 0, 0, 0, 0, 1, 2, 2, 1, 1, 3]
        self.register_buffer("src", torch.tensor([source[i] for i in ids]))
        self.value = nn.Linear(1, 128)
        self.source = nn.Embedding(4, 128)
        self.lag = nn.Embedding(5, 128)
        self.state = nn.Parameter(torch.randn(1, 1, 128) * 0.02)
        self.blocks = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    128, 8, 256, 0.15, "gelu", batch_first=True, norm_first=True
                )
                for _ in range(4)
            ]
        )
        self.heads = nn.ModuleList([nn.Linear(128, 1) for _ in range(4)])

    def forward(self, x):
        h = (
            self.value(x.unsqueeze(-1))
            + self.source(self.src)
            + self.lag.weight[: x.size(1), None]
        )
        tokens = torch.cat([self.state.expand(len(x), 1, 128), h.flatten(1, 2)], 1)
        z = self.blocks(tokens)[:, 0]
        return torch.cat([head(z) for head in self.heads], 1), z


def loss(out, y):
    return 3 * F.huber_loss(out[:, :3], y[:, :3]) + 1.5 * F.binary_cross_entropy_with_logits(
        out[:, 3], y[:, 3]
    )


def fit(x, y, s, ids, tr, va, te, seed, epochs, folder, q):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = Temporal(ids).to(device)
    X, Y = [torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x, np.c_[y, s])]
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.01)
    best = float("inf")
    trace = []
    for epoch in range(epochs):
        net.train()
        for idx in torch.randperm(len(X[tr])).split(16):
            opt.zero_grad()
            cost = loss(net(X[tr][idx])[0], Y[tr][idx])
            cost.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = loss(net(X[va])[0], Y[va]).item()
        trace.append(v)
        if v < best:
            best, at, weights = v, epoch, copy.deepcopy(net.state_dict())
        if epoch - at >= 20:
            break
    net.load_state_dict(weights)
    torch.save(weights, folder / "weights.pt")
    np.savetxt(folder / "validation_loss.csv", trace, header="loss")
    with torch.no_grad():
        out, z = net(X[te])
        net.train()
        draws = torch.stack([net(X[te])[0][:, :3] for _ in range(20)]).cpu().numpy()
        sd = (draws.std(0) / y[tr].std(0).clip(1e-6)).mean(1)
        np.savez(
            folder / "states.npz",
            origin=(q[te] - 1).astype(str).to_numpy(dtype=str),
            z=z.cpu().numpy(),
            uncertainty=sd,
            forecast=out[:, :3].cpu().numpy(),
            interval=np.percentile(draws, [5, 95], axis=0),
        )
    return out[:, 3].sigmoid().cpu().numpy(), out[:, :3].cpu().numpy()
