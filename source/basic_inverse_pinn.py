"""Basic PyTorch inverse PINN for NVIDIA's 2D heat-sink example.

Problem, data preparation, losses and detached physics terms follow:
https://github.com/NVIDIA/physicsnemo/tree/main/examples/cfd/inverse_pinns
PhysicsNeMo is Apache-2.0 licensed. This implementation uses plain PyTorch.

The supplied CSV contains interior observations only. The original example is
steady and imposes no explicit initial or boundary loss. This implementation
does the same; it does not establish boundary accuracy. All observations are
used for training, so the printed losses are not independent test metrics.
"""

import argparse
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


class MLP(nn.Module):
    """Match PhysicsNeMo's default: six 512-wide SiLU layers, Xavier init."""

    def __init__(self, out_features, width=512, layers=6):
        super().__init__()
        modules = []
        in_features = 2
        for _ in range(layers):
            layer = nn.Linear(in_features, width)
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
            modules.extend((layer, nn.SiLU()))
            in_features = width
        output = nn.Linear(in_features, out_features)
        nn.init.xavier_uniform_(output.weight)
        nn.init.zeros_(output.bias)
        modules.append(output)
        self.network = nn.Sequential(*modules)

    def forward(self, x):
        return self.network(x)


def gradient(value, coordinates):
    return torch.autograd.grad(
        value, coordinates, grad_outputs=torch.ones_like(value), create_graph=True
    )[0]


def residuals(flow, c, xy, nu, diffusivity):
    """Compute steady incompressible NS and advection-diffusion residuals.

    Detach predicted fields and spatial derivatives exactly as the official
    inverse example does: physics loss updates coefficients, not field nets.
    """
    u, v, p = flow[:, 0:1], flow[:, 1:2], flow[:, 2:3]
    du, dv, dp, dc = (gradient(z, xy) for z in (u, v, p, c))
    u_xx = gradient(du[:, 0:1], xy)[:, 0:1]
    u_yy = gradient(du[:, 1:2], xy)[:, 1:2]
    v_xx = gradient(dv[:, 0:1], xy)[:, 0:1]
    v_yy = gradient(dv[:, 1:2], xy)[:, 1:2]
    c_xx = gradient(dc[:, 0:1], xy)[:, 0:1]
    c_yy = gradient(dc[:, 1:2], xy)[:, 1:2]
    u, v, du, dv, dp, dc = (z.detach() for z in (u, v, du, dv, dp, dc))
    continuity = du[:, 0:1] + dv[:, 1:2]
    momentum_x = u * du[:, 0:1] + v * du[:, 1:2] + dp[:, 0:1] - nu * (u_xx.detach() + u_yy.detach())
    momentum_y = u * dv[:, 0:1] + v * dv[:, 1:2] + dp[:, 1:2] - nu * (v_xx.detach() + v_yy.detach())
    advection_diffusion = u * dc[:, 0:1] + v * dc[:, 1:2] - diffusivity * (c_xx.detach() + c_yy.detach())
    return continuity, momentum_x, momentum_y, advection_diffusion


def load_data(path):
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}. Put the CSV next to this script or use --data PATH.")
    data = np.genfromtxt(path, delimiter=",", names=True)
    required = ("Points0", "Points1", "U0", "U1", "p", "T")
    missing = [name for name in required if name not in data.dtype.names]
    if missing:
        raise ValueError(f"Missing dataset columns: {missing}")
    coords = np.column_stack((data["Points0"], data["Points1"]))
    fields = np.column_stack((data["U0"], data["U1"], data["p"]))
    c = (data["T"] / 293.498 - 1.0).reshape(-1, 1)
    if not all(np.isfinite(x).all() for x in (coords, fields, c)):
        raise ValueError("Dataset contains non-finite values.")
    return coords, fields, c


def main():
    parser = argparse.ArgumentParser(description="Basic PyTorch heat-sink inverse PINN")
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "heat_sink_Pr5_clipped2.csv")
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--weight-ns", type=float, default=1.0)
    parser.add_argument("--weight-ad", type=float, default=1.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--log-file", type=Path, default=None, help="Optional new CSV file for training logs")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.log_every, args.width, args.layers) <= 0:
        parser.error("steps, batch size, log frequency, width and layers must be positive")
    if not all(math.isfinite(w) and w >= 0 for w in (args.weight_ns, args.weight_ad)):
        parser.error("loss weights must be finite and nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    coords, fields, scalar = load_data(args.data)
    if args.batch_size > len(coords):
        parser.error(f"batch size exceeds dataset size {len(coords)}")
    flow_net = MLP(3, args.width, args.layers).to(device)
    heat_net = MLP(1, args.width, args.layers).to(device)
    log_nu = nn.Parameter(torch.tensor(math.log(0.1), device=device))
    log_d = nn.Parameter(torch.tensor(math.log(0.1), device=device))
    optimizer = torch.optim.Adam(list(flow_net.parameters()) + list(heat_net.parameters()) + [log_nu, log_d], lr=0.001)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95 ** (1.0 / 500))

    log_handle, writer = None, None
    if args.log_file is not None:
        log_handle = args.log_file.open("x", newline="", encoding="utf-8")
        writer = csv.writer(log_handle)
        writer.writerow(["step", "loss", "data", "ns", "ad", "nu", "D", "lr", "elapsed_s"])
    print(f"device={device} | data={len(coords)} points | seed={args.seed} | steps={args.steps}", flush=True)
    print("Training on all interior observations; no independent test or boundary data.", flush=True)
    started = time.perf_counter()
    try:
        for step in range(args.steps):
            indices = np.random.choice(len(coords), size=args.batch_size, replace=False)
            xy = torch.tensor(coords[indices], dtype=torch.float32, device=device, requires_grad=True)
            target_flow = torch.tensor(fields[indices], dtype=torch.float32, device=device)
            target_c = torch.tensor(scalar[indices], dtype=torch.float32, device=device)
            optimizer.zero_grad()
            flow, c = flow_net(xy), heat_net(xy)
            nu, diffusivity = log_nu.exp(), log_d.exp()
            data_loss = nn.functional.mse_loss(flow, target_flow) + nn.functional.mse_loss(c, target_c)
            continuity, mx, my, ad = residuals(flow, c, xy, nu, diffusivity)
            ns_loss = (continuity.square() + mx.square() + my.square()).mean()
            ad_loss = ad.square().mean()
            loss = data_loss + args.weight_ns * ns_loss + args.weight_ad * ad_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            loss.backward()
            optimizer.step()
            scheduler.step()
            if step % args.log_every == 0 or step == args.steps - 1:
                # Losses and coefficients refer to the same pre-update forward pass.
                row = [step, loss.item(), data_loss.item(), ns_loss.item(), ad_loss.item(), nu.item(), diffusivity.item(), scheduler.get_last_lr()[0], time.perf_counter() - started]
                print(f"step {row[0]:6d} | loss={row[1]:.6e} data={row[2]:.6e} ns={row[3]:.6e} ad={row[4]:.6e} | nu={row[5]:.6f} D={row[6]:.6f} | lr={row[7]:.6e} | time={row[8]:.1f}s", flush=True)
                if writer:
                    writer.writerow(row)
                    log_handle.flush()
    finally:
        if log_handle:
            log_handle.close()
    print(f"Training finished in {time.perf_counter() - started:.1f} s.", flush=True)
    print(f"Final post-update coefficients: nu={log_nu.exp().item():.8f}, D={log_d.exp().item():.8f}", flush=True)


if __name__ == "__main__":
    main()
