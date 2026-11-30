"""A dependency-light RAU interval-loss smoke test on a tiny differentiable rank proxy."""
import torch


torch.manual_seed(20261130)
score = torch.nn.Parameter(torch.tensor([0.2, 1.4, -0.3], dtype=torch.float64))
target_lo = torch.tensor([0.8, 0.9, 0.1], dtype=torch.float64)
target_hi = torch.tensor([1.0, 1.1, 0.3], dtype=torch.float64)
optimizer = torch.optim.Adam([score], lr=0.08)


def interval_loss(value):
    return (torch.relu(target_lo - value) + torch.relu(value - target_hi)).mean()


before = float(interval_loss(score).detach())
for _ in range(40):
    optimizer.zero_grad()
    loss = interval_loss(score)
    loss.backward()
    optimizer.step()
after = float(interval_loss(score).detach())

if not after < before or not torch.isfinite(score).all():
    raise SystemExit(f"RAU smoke failed: {before} -> {after}")
print(f"RAU interval smoke passed: {before:.6f} -> {after:.6f}")
