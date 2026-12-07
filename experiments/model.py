import torch
import torch.nn as nn
import torch.nn.functional as F
from mup import MuReadout, set_base_shapes


def _init_linear(layer, zero=False):
    # std 1/sqrt(fan_in) keeps each output coordinate O(1) at any width.
    if zero:
        nn.init.zeros_(layer.weight)
    else:
        nn.init.normal_(layer.weight, std=layer.in_features ** -0.5)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class Attention(nn.Module):
    def __init__(self, width, n_heads):
        super().__init__()
        self.n_heads, self.d_head = n_heads, width // n_heads
        self.q = nn.Linear(width, width)
        # A key bias adds the same amount to every logit in a row, which softmax ignores.
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        _init_linear(self.q, zero=True)  # all logits 0 at init, so attention starts uniform
        for layer in (self.k, self.v, self.out):
            _init_linear(layer)

    def forward(self, x, return_diag=False):
        B, T, N = x.shape
        q, k, v = (f(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
                   for f in (self.q, self.k, self.v))
        # µP: q and k become correlated during training, so q·k grows like d_head, not sqrt(d_head).
        y = F.scaled_dot_product_attention(q, k, v, scale=1.0 / self.d_head)
        out = self.out(y.transpose(1, 2).reshape(B, T, N))
        if not return_diag:
            return out
        # Compute raw attention logits under no_grad so diagnostics never change forward/backward math.
        with torch.no_grad():
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / self.d_head
            max_attn = scores.abs().max()
        return out, max_attn


class MLP(nn.Module):
    def __init__(self, width, mult=4):
        super().__init__()
        self.fc1 = nn.Linear(width, mult * width)
        self.fc2 = nn.Linear(mult * width, width)
        _init_linear(self.fc1)
        _init_linear(self.fc2)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, width, n_heads, branch_mult, use_layernorm):
        super().__init__()
        self.branch_mult = branch_mult
        norm = (lambda: nn.LayerNorm(width)) if use_layernorm else nn.Identity
        self.norm1, self.attn = norm(), Attention(width, n_heads)
        self.norm2, self.mlp = norm(), MLP(width)

    def forward(self, h, return_diag=False):
        if not return_diag:
            h = h + self.branch_mult * self.attn(self.norm1(h))
            return h + self.branch_mult * self.mlp(self.norm2(h))
        attn_out, max_attn = self.attn(self.norm1(h), return_diag=True)
        h = h + self.branch_mult * attn_out
        h = h + self.branch_mult * self.mlp(self.norm2(h))
        return h, max_attn


class ViT(nn.Module):
    def __init__(self, depth, width, n_heads=4, patch_size=4, image_size=32, num_classes=10,
                 use_layernorm=False, residual_scale="inv_sqrt_L"):
        super().__init__()
        assert width % n_heads == 0
        assert residual_scale in ("none", "inv_sqrt_L")
        self.patch_size = patch_size
        n_tokens = (image_size // patch_size) ** 2
        self.embed = nn.Linear(3 * patch_size ** 2, width)  # equivalent to a stride-p conv
        _init_linear(self.embed)
        self.pos = nn.Parameter(0.02 * torch.randn(n_tokens, width))
        # L = number of blocks; both branches of every block get 1/sqrt(L).
        branch_mult = depth ** -0.5 if residual_scale == "inv_sqrt_L" else 1.0
        self.blocks = nn.ModuleList(Block(width, n_heads, branch_mult, use_layernorm)
                                    for _ in range(depth))
        self.norm = nn.LayerNorm(width) if use_layernorm else nn.Identity()
        self.readout = MuReadout(width, num_classes)
        _init_linear(self.readout)

    def patchify(self, x):
        p = self.patch_size
        B, C, H, W = x.shape
        x = x.reshape(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(B, (H // p) * (W // p), C * p * p)

    def forward(self, x, return_hiddens=False, return_diag=False):
        h = self.embed(self.patchify(x)) + self.pos
        hiddens, attn_maxes, resid_rms = [], [], []
        for block in self.blocks:
            if return_diag:
                h, max_attn = block(h, return_diag=True)
                attn_maxes.append(max_attn)
                resid_rms.append(h.detach().float().pow(2).mean().sqrt())
            else:
                h = block(h)
            if return_hiddens:
                hiddens.append(h.detach())
        logits = self.readout(self.norm(h).mean(dim=1))
        if return_diag:
            attn_stack = torch.stack(attn_maxes)
            resid_stack = torch.stack(resid_rms)
            diag = {
                "max_attn_logit": attn_stack.max().item(),
                "max_attn_block": int(attn_stack.argmax().item()),
                "resid_rms_last": resid_stack[-1].item(),
                "resid_rms_max": resid_stack.max().item(),
                "resid_rms_max_block": int(resid_stack.argmax().item()),
                "logit_rms": logits.detach().float().pow(2).mean().sqrt().item(),
                "logit_max": logits.detach().float().abs().max().item(),
            }
            return (logits, hiddens, diag) if return_hiddens else (logits, diag)
        return (logits, hiddens) if return_hiddens else logits


def build_model(depth, width, base_width=64, delta_width=128, **kwargs):
    model = ViT(depth, width, **kwargs)
    # mup finds which dimensions scale with width by comparing two shape-only copies.
    with torch.device("meta"):
        base = ViT(depth, base_width, **kwargs)
        delta = ViT(depth, delta_width, **kwargs)
    set_base_shapes(model, base, delta=delta)
    return model


def _self_test():
    from mup import MuAdam

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        from data import get_loaders
        x, y = next(iter(get_loaders(num_workers=0)["val"]))
        x, y, src = x[:256], y[:256], "256 CIFAR-10 val images"
    except Exception as e:
        x, y = torch.randn(256, 3, 32, 32), torch.randint(0, 10, (256,))
        src = f"random images (data not loaded: {type(e).__name__})"
    x, y = x.to(device), y.to(device)
    print(f"device: {device}, input: {src}\n")

    print("1. Shape test (width 256)")
    for depth in (4, 32):
        m = build_model(depth, 256).to(device)
        n_params = sum(p.numel() for p in m.parameters())
        print(f"   depth {depth:2d}: logits {tuple(m(x[:8]).shape)}, {n_params / 1e6:.1f}M params")

    print("\n2. Depth check at init: RMS of the residual stream after the last block (width 256)")
    configs = [("none", False), ("inv_sqrt_L", False), ("none", True)]
    print(f"   {'depth':>5} {'none':>12} {'inv_sqrt_L':>12} {'none + LN':>12} {'sqrt(L)':>8}")
    with torch.no_grad():
        m = build_model(1, 256).to(device)
        print(f"   {'embed':>5} {(m.embed(m.patchify(x)) + m.pos).pow(2).mean().sqrt().item():12.3g}")
        for depth in (1, 2, 4, 8, 16, 32, 64):
            row = []
            for scale, ln in configs:
                m = build_model(depth, 256, residual_scale=scale, use_layernorm=ln).to(device)
                row.append(m(x, return_hiddens=True)[1][-1].pow(2).mean().sqrt().item())
            print(f"   {depth:5d} " + " ".join(f"{v:12.3g}" for v in row) + f" {depth ** 0.5:8.2f}")

    print("\n3. Gradient check (depth 4): two MuAdam steps")
    m = build_model(4, 256).to(device)
    opt = MuAdam(m.parameters(), lr=1e-3)
    for step in (1, 2):
        opt.zero_grad()
        loss = F.cross_entropy(m(x), y)
        loss.backward()
        no_grad = [n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
        print(f"   step {step}: loss {loss.item():.3f}; params with zero grad: {no_grad or 'none'}")
        opt.step()
    print("   (step 1: keys get no gradient because queries start at 0, so q·k = 0 whatever k is;"
          " expected)")


if __name__ == "__main__":
    _self_test()
