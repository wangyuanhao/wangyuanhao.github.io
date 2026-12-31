"""A minimal DDPM demo with 256 × 256 RGB images from Oxford Flowers 102.

Run `python minimal_ddpm_demo.py`. Pass `--show` to open the figure as well.
"""

import argparse
import math
import tarfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


# ── Dataset: Oxford Flowers 102 ──

def flowers102(root):
    """Download and extract all 8,189 images for unconditional generation."""
    root.mkdir(parents=True, exist_ok=True)

    if len(list(root.glob("image_*.jpg"))) == 8189:
        return root

    url = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz"
    archive = root / "102flowers.tgz"

    if not archive.exists():
        print("Downloading Oxford Flowers 102...")
        torch.hub.download_url_to_file(
            url, str(archive), hash_prefix="2d01ecc807db4629"
        )

    with tarfile.open(archive, "r:gz") as dataset:
        for member in dataset:
            name = Path(member.name).name
            if member.isfile() and name.startswith("image_") and name.endswith(".jpg"):
                (root / name).write_bytes(dataset.extractfile(member).read())

    if len(list(root.glob("image_*.jpg"))) != 8189:
        raise RuntimeError(f"Incomplete dataset. Check {archive}.")

    return root


class Images(Dataset):
    """Load RGB images and normalize pixel intensities to [-1, 1]."""

    def __init__(self, root, limit=None):
        extensions = {".jpg", ".jpeg", ".png", ".webp"}
        paths = (p for p in root.rglob("*")
                 if p.is_file() and p.suffix.lower() in extensions)
        self.paths = sorted(paths)[:limit]

        if not self.paths:
            raise ValueError(f"No images found in {root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = ImageOps.fit(
                image.convert("RGB"), (256, 256),
                method=Image.Resampling.LANCZOS
            )
            x = torch.from_numpy(np.array(image)).permute(2, 0, 1)

        return x.float() / 127.5 - 1  # (3, 256, 256)


# ── Model: time-conditioned U-Net ──

class Block(nn.Module):
    """A residual convolutional block conditioned on time."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(n_in, n_out, 3, padding=1),
            nn.GroupNorm(8, n_out),
            nn.SiLU()
        )
        self.time = nn.Linear(128, n_out)
        self.out = nn.Sequential(
            nn.GroupNorm(8, n_out),
            nn.SiLU(),
            nn.Conv2d(n_out, n_out, 3, padding=1)
        )
        self.skip = nn.Conv2d(n_in, n_out, 1) if n_in != n_out else nn.Identity()

    def forward(self, x, time):
        h = self.conv(x) + self.time(time)[:, :, None, None]
        return self.skip(x) + self.out(h)


class NoisePredictor(nn.Module):
    """Predict epsilon from a noisy image x_t and its time step t."""

    def __init__(self):
        super().__init__()

        # Sinusoidal time embedding.
        frequencies = torch.exp(-math.log(10000) * torch.arange(32) / 32)
        self.register_buffer("frequencies", frequencies)
        self.time = nn.Sequential(
            nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128)
        )

        channels = [3, 32, 64, 96, 128, 192, 256]
        pairs = list(zip(channels[:-1], channels[1:]))

        self.down = nn.ModuleList(Block(a, b) for a, b in pairs[:-1])
        self.middle = Block(*pairs[-1])
        self.up = nn.ModuleList(Block(a + b, a) for a, b in reversed(pairs[1:]))
        self.output = nn.Conv2d(32, 3, 3, padding=1)

    def forward(self, x_t, t):
        angles = t[:, None] * self.frequencies[None, :]
        time = self.time(torch.cat((angles.sin(), angles.cos()), dim=1))

        # Encoder: 256 -> 128 -> 64 -> 32 -> 16 -> 8.
        h, skips = x_t, []
        for block in self.down:
            h = block(h, time)
            skips.append(h)
            h = F.avg_pool2d(h, 2)

        h = self.middle(h, time)  # (batch, 256, 8, 8)

        # Decoder with skip connections.
        for block in self.up:
            h = F.interpolate(h, scale_factor=2, mode="nearest")
            h = block(torch.cat((h, skips.pop()), dim=1), time)

        return self.output(h)  # (batch, 3, 256, 256)


# ── Forward diffusion process ──

def make_schedule(device, steps=1000):
    """Construct a linear variance schedule."""

    beta = torch.linspace(1e-4, 0.02, steps, device=device) * (1000 / steps)
    beta = F.pad(beta, (1, 0))  # Reserve index 0 for clean images.

    # $\alpha_t = 1 - \beta_t$
    # $\bar{\alpha}_t = \prod_{i=1}^{t}\alpha_i$
    alpha = 1 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)

    return beta, alpha, alpha_bar


def q_sample(x_0, t, noise, alpha_bar):
    """Draw x_t directly from q(x_t | x_0)."""

    # $x_t = \sqrt{\bar{\alpha}_t} x_0
    #        + \sqrt{1-\bar{\alpha}_t} \epsilon$
    a = alpha_bar[t][:, None, None, None]

    return a.sqrt() * x_0 + (1 - a).sqrt() * noise


# ── Training objective ──

def simple_loss(model, x_0, alpha_bar):
    """Draw one time step and one noise tensor per image."""

    # $t \sim \mathrm{Uniform}\{1,\ldots,T\}$
    t = torch.randint(1, len(alpha_bar), (len(x_0),), device=x_0.device)

    # $\epsilon \sim \mathcal{N}(0,I)$
    noise = torch.randn_like(x_0)
    x_t = q_sample(x_0, t, noise, alpha_bar)

    # $L_{\mathrm{simple}} =
    # \mathbb{E}_{t,x_0,\epsilon}
    # \|\epsilon-\epsilon_\theta(x_t,t)\|_2^2$
    predicted_noise = model(x_t, t)

    return F.mse_loss(predicted_noise, noise)


# ── Reverse denoising process ──

@torch.no_grad()
def sample(model, beta, alpha, alpha_bar, n_images=4):
    """Generate new images starting from standard Gaussian noise."""

    steps = len(beta) - 1

    # $x_T \sim \mathcal{N}(0,I)$
    x_t = torch.randn(n_images, 3, 256, 256, device=beta.device)

    snapshots = {0, steps // 20, steps // 10, steps // 4, steps // 2}
    trajectory = {steps: x_t[0].cpu()}

    for i in range(steps, 0, -1):
        t = torch.full((n_images,), i, device=x_t.device, dtype=torch.long)
        noise = model(x_t, t)

        # $\hat{x}_0 =
        # (x_t-\sqrt{1-\bar{\alpha}_t}\epsilon_\theta(x_t,t))
        # / \sqrt{\bar{\alpha}_t}$
        x_0 = (x_t - (1 - alpha_bar[i]).sqrt() * noise) / alpha_bar[i].sqrt()
        x_0 = x_0.clamp(-1, 1)

        # Posterior mean $\tilde{\mu}_t(x_t,\hat{x}_0)$.
        mean = (
            alpha[i].sqrt() * (1 - alpha_bar[i - 1]) * x_t
            + alpha_bar[i - 1].sqrt() * beta[i] * x_0
        ) / (1 - alpha_bar[i])

        # $\sigma_t^2 = \tilde{\beta}_t$
        variance = beta[i] * (1 - alpha_bar[i - 1]) / (1 - alpha_bar[i])

        # $x_{t-1} = \mu_\theta(x_t,t) + \sigma_t z$
        x_t = mean + variance.sqrt() * torch.randn_like(x_t) if i > 1 else x_0

        if i - 1 in snapshots:
            trajectory[i - 1] = x_t[0].cpu()

    return x_t.cpu(), trajectory


# ── Visualization: training, forward diffusion and reverse denoising ──

def plot_demo(history, x_0, generated, reverse, beta, alpha):
    """Show one forward path and an independent reverse path."""

    forward = {0: x_0}
    x_t = x_0

    for i in range(1, len(beta)):
        x_t = alpha[i].sqrt() * x_t + beta[i].sqrt() * torch.randn_like(x_t)
        if i in reverse:
            forward[i] = x_t

    def show_image(ax, x):
        image = (x.permute(1, 2, 0) / 2 + 0.5).clamp(0, 1)
        ax.imshow(image)
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)

    fig = plt.figure(figsize=(14, 6.8), layout="constrained")
    grid = fig.add_gridspec(3, 6)

    ax = fig.add_subplot(grid[0, :2])
    ax.plot(range(1, len(history) + 1), history,
            color="#245b91", lw=2, marker=".")
    ax.set(title="Training objective", xlabel="Epoch", ylabel="Noise MSE")

    for j, x in enumerate(generated):
        ax = fig.add_subplot(grid[0, j + 2])
        show_image(ax, x)
        ax.set_title(f"Generated sample {j + 1}")

    for row, path, title in (
        (1, forward, "Forward diffusion"),
        (2, reverse, "Reverse denoising")
    ):
        for col, (t, x) in enumerate(path.items()):
            ax = fig.add_subplot(grid[row, col])
            show_image(ax, x)
            ax.set_title(f"$t = {t}$", fontsize=11)
            if col == 0:
                ax.set_ylabel(title, fontsize=11)

    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not 50 <= args.steps <= 1000:
        parser.error("--steps must be between 50 and 1000")

    torch.manual_seed(305)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and torch.backends.mps.is_available():
        device = "mps"

    base = Path(__file__).resolve().parent
    root = args.data_dir or flowers102(base / "data" / "flowers102")
    images = Images(root, args.limit)

    workers = 2 if device == "cuda" else 0
    loader = DataLoader(images, batch_size=args.batch_size, shuffle=True,
                        num_workers=workers, persistent_workers=workers > 0)

    beta, alpha, alpha_bar = make_schedule(device, args.steps)
    model = NoisePredictor().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    history = []

    output = base / "output"
    output.mkdir(exist_ok=True)

    print(f"Device: {device}  Images: {len(images)}")
    print(f"Image shape: {tuple(images[0].shape)}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.

        for x_0 in loader:
            x_0 = x_0.to(device)

            optimizer.zero_grad()
            loss = simple_loss(model, x_0, alpha_bar)
            loss.backward()
            optimizer.step()

            total += loss.detach() * len(x_0)

        history.append(total.item() / len(images))
        print(f"Epoch {epoch:3d}  Noise MSE={history[-1]:.5f}", flush=True)

        torch.save(
            {"model": model.state_dict(), "steps": args.steps, "history": history},
            output / "minimal_ddpm_demo.pt"
        )

    model.eval()
    print(f"Sampling with {args.steps} reverse steps...", flush=True)
    generated, reverse = sample(model, beta, alpha, alpha_bar)

    fig = plot_demo(history, images[0], generated, reverse,
                    beta.cpu(), alpha.cpu())

    figure_path = output / "minimal_ddpm_demo.png"
    fig.savefig(figure_path, dpi=180)
    print(f"Figure saved to {figure_path}")

    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()