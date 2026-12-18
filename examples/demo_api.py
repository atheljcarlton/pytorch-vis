"""Example: Using pytorch-vis as an importable Python API to visualize a PyTorch network."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_vis as pv


class DemoNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 2, kernel_size=3, padding=1)
        self.fc = nn.Linear(2 * 4 * 4, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv(x))
        return self.fc(h.flatten(1))


if __name__ == "__main__":
    model = DemoNet()
    x = torch.randn(1, 1, 4, 4, requires_grad=True)

    # Trace full forward + backward pass of any nn.Module
    session = pv.trace_model(model, x, backward=True)
    print(f"Captured {len(session.tensors)} tensors and {len(session.ops)} ATen ops")

    # Launch the 3D retro voxel visualizer directly:
    pv.show(session)
