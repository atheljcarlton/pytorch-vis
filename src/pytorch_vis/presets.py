"""Built-in interactive PyTorch presets for the pytorch-vis retro IDE."""

PRESETS: list[dict[str, str]] = [
    {
        "id": "broadcast",
        "title": "01 BROADCAST",
        "description": "2D & 3D tensor broadcasting: watch singleton & missing dims expand as ghost voxels before fusing",
        "code": """# Broadcast Magic: Watch singleton & missing dimensions expand in 3D!
a = torch.tensor([[1.0],
                  [2.0],
                  [3.0]])           # shape (3, 1)

b = torch.tensor([[10.0, 20.0, 30.0, 40.0]])  # shape (1, 4)

# (3, 1) + (1, 4) -> (3, 4) via dual-axis broadcast
c = a + b

# 3D rank promotion: (2, 1, 1) * (3, 4) -> (2, 3, 4)
scale = torch.tensor([[[1.0]], [[-1.0]]])
volume = scale * c
""",
    },
    {
        "id": "matmul",
        "title": "02 MATMUL",
        "description": "Matrix multiplication dot-product sweep & activation nonlinearity",
        "code": """# Matrix Multiplication: Row x Col inner-product sweep
A = torch.tensor([
    [1.0,  0.5, -1.0],
    [0.0,  2.0,  0.5],
    [-1.5, 1.0,  1.5],
    [2.0, -0.5,  0.0],
])  # (4, 3)

B = torch.tensor([
    [ 1.0, -1.0,  0.5,  2.0,  0.0],
    [ 0.5,  1.5, -0.5,  0.0,  1.0],
    [-1.0,  0.5,  2.0, -1.5,  0.5],
])  # (3, 5)

C = A @ B                  # (4, 5)
bias = torch.tensor([[0.5, -0.5, 0.25, 0.0, 1.0]])
out = torch.relu(C + bias) # broadcast bias + ReLU
""",
    },
    {
        "id": "permute_view",
        "title": "03 SHAPE & VIEW",
        "description": "Every voxel flies to its exact new 3D coordinate across reshape, permute & transpose",
        "code": """# Shape Morphing: Track every single voxel across view & permute!
x = torch.arange(1, 25, dtype=torch.float32)  # 1D array (24,)

# Reflow 1D array -> 3D tiled matrices (2, 3, 4)
cube = x.reshape(2, 3, 4)

# Permute axes (D, H, W) -> (W, D, H): every voxel flies to new coords
perm = cube.permute(2, 0, 1)  # (4, 2, 3)

# Transpose last two dims & flatten back to 2D
mat = perm.transpose(1, 2).reshape(4, 6)
""",
    },
    {
        "id": "conv2d",
        "title": "04 CONV2D 4D",
        "description": "4D tensor (N, C, H, W) tiled cuboids + 2D convolution & max pooling",
        "code": """# 4D Tensor (N, C, H, W) -> Tiled 3D Cuboids + Conv2D Sliding Kernel
img = torch.randn(1, 2, 5, 5)     # 1 batch, 2 channels, 5x5 grid
kernel = torch.randn(3, 2, 3, 3)  # 3 filters, 2 in_channels, 3x3

feat = F.conv2d(img, kernel, padding=1)  # -> (1, 3, 5, 5)
act = F.gelu(feat)
pooled = F.max_pool2d(act, kernel_size=2) # -> (1, 3, 2, 2)
""",
    },
    {
        "id": "mlp_autograd",
        "title": "05 MLP + GRAD",
        "description": "Neural network forward & backward pass visualizing weights, activations, and .grad",
        "code": """# Neural Network Forward + Autograd Backward Pass
class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 6)
        self.fc2 = nn.Linear(6, 3)

    def forward(self, x):
        h = torch.tanh(self.fc1(x))
        return self.fc2(h)

net = TinyNet()
x = torch.randn(3, 4, requires_grad=True)
target = torch.tensor([[1.0, 0.0, -1.0],
                       [0.0, 1.0,  0.0],
                       [-1.0, 0.5, 1.0]])

pred = net(x)
loss = F.mse_loss(pred, target)
loss.backward()
""",
    },
    {
        "id": "attention",
        "title": "06 ATTENTION",
        "description": "Scaled dot-product attention: Q*K^T scores -> softmax normalization -> V",
        "code": """# Transformer Self-Attention Step-by-Step
T, D = 5, 4
Q = torch.randn(T, D)
K = torch.randn(T, D)
V = torch.randn(T, D)

scores = (Q @ K.t()) / (D ** 0.5)   # (5, 5) affinity matrix
weights = F.softmax(scores, dim=-1) # row-wise normalization
attended = weights @ V              # (5, 4) contextualized tokens
""",
    },
    {
        "id": "reduce_combine",
        "title": "07 REDUCE & CAT",
        "description": "Axis reductions (sum/mean), softmax, concatenation, stack, and padding",
        "code": """# Reductions, Concatenation, Stack & Padding
a = torch.arange(1.0, 13.0).reshape(3, 4)
b = -torch.arange(1.0, 13.0).reshape(3, 4) * 0.5

stacked = torch.stack([a, b], dim=0)     # (2, 3, 4)
col_sum = stacked.sum(dim=1)             # collapse axis 1 -> (2, 4)
joined = torch.cat([a, b], dim=1)        # concat along cols -> (3, 8)
padded = F.pad(a, (1, 1, 1, 1), value=0) # border pad -> (5, 6)
""",
    },
]


# All snippets run under run_live_code with torch, nn and F supplied.
def _example(key: str, title: str, code: str) -> None:
    PRESETS.append(
        dict(
            id=key,
            title=f"{len(PRESETS) + 1:02} {title}",
            description=title,
            code=code.strip() + "\n",
        )
    )


_example(
    "aliases",
    "STRIDES",
    """
# Equal values, distinct logical positions and shared storage
x = torch.ones(4, 6)
crop = x[1:, ::2]
transposed = crop.t()
shared = transposed[:1].expand(4, -1)
materialized = transposed.contiguous()
crop.add_(5)
after = x.clone()
""",
)
_example(
    "rank",
    "RANK SIX",
    """
x = torch.arange(48).reshape(2, 2, 1, 2, 3, 2)
y = x.permute(3, 4, 2, 0, 5, 1)
z = y.reshape(4, 6, 2)
b = torch.arange(3).reshape(1, 3, 1, 1, 1, 1)
out = y + b
""",
)
_example(
    "lookup",
    "INDEX & EMBED",
    """
table = torch.arange(18.).reshape(6, 3)
idx = torch.tensor([4, 1, 4])
tokens = F.embedding(idx, table)
picked = table[idx, [0, 2, 1]]
positive = tokens[tokens > 6]
values, indices = tokens.sort(stable=True)
""",
)
_example(
    "collisions",
    "SCATTER",
    """
x = torch.arange(8.).reshape(2, 4)
idx = torch.tensor([[2, 2, 1], [0, 3, 0]])
picked = torch.gather(x, 1, idx)
out = torch.zeros_like(x).scatter_add(1, idx, picked)
peak = x.scatter_reduce(1, idx, picked, "amax")
""",
)
_example(
    "einsum",
    "EINSUM",
    """
a = torch.randn(2, 3, 3)
b = torch.randn(1, 3, 4)
c = torch.randn(4, 2)
batched = a @ b
diag = torch.einsum("...ii,...ij->...j", a, b)
chain = torch.einsum("bij,bjk,kl->bil", a, b, c)
""",
)
_example(
    "spatial",
    "GROUPS",
    """
image = torch.randn(1, 4, 6, 6)
filters = torch.randn(4, 2, 2, 2)
y = F.conv2d(image, filters, groups=2, dilation=2, padding=1)
local = F.avg_pool2d(y, 3, stride=2, padding=1)
z = F.interpolate(local, (5, 4), mode="bilinear", align_corners=False)
""",
)
_example(
    "complex",
    "SPECTRUM",
    """
t = torch.arange(8.) * (torch.pi / 4)
wave = torch.complex(t.cos(), t.sin())
spectrum = torch.fft.fft(wave)
restored = torch.fft.ifft(spectrum)
components = torch.view_as_real(restored)
""",
)
_example(
    "sparse",
    "SPARSE COO",
    """
idx = torch.tensor([[0, 1, 1], [2, 0, 0]])
values = torch.tensor([4., 2., -1.])
a = torch.sparse_coo_tensor(idx, values, (3, 3))
dense = a.coalesce().to_dense()
out = torch.sparse.mm(a, torch.randn(3, 2))
""",
)
_example(
    "precision",
    "PRECISION",
    """
x = torch.tensor([2**60 + 1, 2**60 + 2])
rounded = x.float()
same = rounded[0] == rounded[1]
mask = torch.tensor([True, False, True])
special = torch.tensor([float("inf"), float("-inf"), float("nan")])
unknown = torch.empty(4)
initialized = unknown.fill_(7)
""",
)
_example(
    "residual",
    "RESIDUAL",
    """
layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(6)])
x = torch.randn(3, 4, requires_grad=True)
h = x
for layer in layers:
    h = h + F.silu(layer(h))
h.square().mean().backward()
""",
)
_example(
    "transformer",
    "TRANSFORMER",
    """
# One pre-norm causal Transformer block, two heads
B, T, C, H = 1, 4, 8, 2
token = nn.Embedding(12, C)
pos = nn.Embedding(T, C)
project = nn.Linear(C, 3*C)
mix = nn.Linear(C, C)
mlp = nn.Sequential(nn.Linear(C, 16), nn.GELU(), nn.Linear(16, C))
head = nn.Linear(C, 12)
ids = torch.tensor([[1, 3, 2, 0]])
x = token(ids) + pos(torch.arange(T))
norm = F.layer_norm(x, (C,))
qkv = project(norm).view(B, T, 3, H, C//H)
q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
scores = q @ k.transpose(-2, -1)
scaled = scores / (C//H)**0.5
causal = torch.ones(T,T,dtype=torch.bool).tril()
padding = (ids != 0)[:,None,None,:]
masked = scaled.masked_fill(~(causal & padding), -torch.inf)
prob = masked.softmax(-1)
context = prob @ v
merged = context.transpose(1,2).reshape(B,T,C)
residual = x + mix(merged)
feed = mlp(F.layer_norm(residual, (C,)))
out = residual + feed
logits = head(F.layer_norm(out, (C,)))
""",
)
_example(
    "experts",
    "EXPERTS",
    """
x = torch.randn(5, 3)
gate = nn.Linear(3, 2)
experts = nn.ModuleList([nn.Linear(3, 3) for _ in range(2)])
p = gate(x).softmax(-1)
routes = p.argmax(-1)
out = torch.zeros_like(x)
for j, expert in enumerate(experts):
    rows = (routes == j).nonzero().flatten()
    chosen = expert(x.index_select(0, rows))
    out = out.index_add(0, rows, chosen * p[rows, j:j+1])
""",
)
_example(
    "cache",
    "KV CACHE",
    """
embed = nn.Embedding(9, 4)
project = nn.Linear(4, 12)
head = nn.Linear(4, 9)
ids = torch.tensor([2])
keys = torch.zeros(0, 4)
values = torch.zeros(0, 4)
for _ in range(4):
    q, k, v = project(embed(ids[-1:])).chunk(3, -1)
    keys = torch.cat([keys, k])
    values = torch.cat([values, v])
    attn = (q @ keys.t() / 2).softmax(-1)
    next_id = head(attn @ values).argmax(-1)
    ids = torch.cat([ids, next_id])
""",
)
_example(
    "training",
    "ADAMW",
    """
net = nn.Linear(3, 2)
opt = torch.optim.AdamW(net.parameters(), lr=0.01, foreach=False)
x = torch.randn(2, 3)
for step in range(2):
    opt.zero_grad(set_to_none=True)
    loss = net(x).square().mean()
    loss.backward()
    opt.step()
    momentum = opt.state[net.weight]["exp_avg"]
    second = opt.state[net.weight]["exp_avg_sq"]
""",
)
_example(
    "fused",
    "FUSED ATTENTION",
    """
q, k, v = torch.randn(3, 1, 2, 4, 3).unbind()
out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
""",
)


_example(
    "indexed_grad",
    "INDEX GRAD",
    """
weights = torch.randn(5, 3, requires_grad=True)
idx = torch.tensor([3, 1, 3, 2])
tokens = F.embedding(idx, weights)
loss = tokens.square().sum()
loss.backward()
updates = torch.ones(4,3)
combined = weights.detach().index_put((idx,), updates, accumulate=True)
""",
)
_example(
    "cnn_grad",
    "POOL GRAD",
    """
image = torch.randn(1, 1, 5, 5, requires_grad=True)
pooled, selected = F.max_pool2d(image, 3, 1, return_indices=True)
pooled.sum().backward()
""",
)
_example(
    "normalization",
    "NORMALIZE",
    """
image = torch.randn(2, 4, 2, 2)
groups = F.group_norm(image, 2)
batch = F.batch_norm(groups, None, None, training=True)
norm = F.layer_norm(batch, (2, 2))
prob = norm.softmax(-1)
""",
)
_example(
    "linear_algebra",
    "DECOMPOSE",
    """
a = torch.randn(4, 3)
u, s, vh = torch.linalg.svd(a, full_matrices=False)
# Reconstruction identity, independent of the backend SVD algorithm
restored = (u * s) @ vh
error = (restored - a).abs().max()
q, r = torch.linalg.qr(a)
qr = q @ r
""",
)
_example(
    "rnn_lstm",
    "LSTM CELL",
    """
# Recurrent LSTM cell unrolled over 3 time steps
cell = nn.LSTMCell(4, 3)
seq = torch.randn(3, 2, 4)
h = torch.zeros(2, 3)
c = torch.zeros(2, 3)
states = []
for t in range(3):
    h, c = cell(seq[t], (h, c))
    states.append(h)
out = torch.stack(states, dim=0)
""",
)
_example(
    "swiglu_rope",
    "SWIGLU + ROPE",
    """
# Modern LLM block: RMS-style norm, RoPE pairs, and SwiGLU gated FFN
x = torch.randn(1, 4, 6)
inv_rms = (x.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
normed = x * inv_rms
x0, x1 = normed.reshape(1, 4, 3, 2).unbind(-1)
theta = torch.arange(4.).unsqueeze(-1) * torch.tensor([1.0, 0.3, 0.1])
rope = torch.stack([x0 * theta.cos() - x1 * theta.sin(), x0 * theta.sin() + x1 * theta.cos()], dim=-1).flatten(2)
w_gate = torch.randn(6, 8)
w_up = torch.randn(6, 8)
gated = F.silu(rope @ w_gate) * (rope @ w_up)
""",
)
_example(
    "quant_sparse_csr",
    "QUANT + CSR",
    """
# Per-tensor quantization, CSR sparse matrix, and repeat_interleave
x = torch.tensor([[0.0, 1.5], [-0.75, 2.25]])
q = torch.quantize_per_tensor(x, 0.25, 0, torch.quint8)
dq = q.dequantize()
dense = torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, -3.0]])
csr = dense.to_sparse_csr()
repeated = x.repeat_interleave(torch.tensor([2, 1]), dim=0)
""",
)

_example(
    "cross_entropy",
    "CLASS LOSS",
    """
logits = torch.randn(3, 4, requires_grad=True)
labels = torch.tensor([2, 0, 2])
weights = torch.tensor([1., 2., 3., 1.])
loss = F.cross_entropy(logits, labels, weight=weights)
loss.backward()
""",
)
_example(
    "spatial_grad",
    "CNN BACKWARD",
    """
img = torch.randn(1, 4, 4, 4, requires_grad=True)
net = nn.Sequential(
    nn.Conv2d(4, 4, 2, groups=2, stride=2),
    nn.BatchNorm2d(4),
    nn.PReLU(4),
    nn.LayerNorm((4,2,2))
)
out = net(img)
seed = torch.randn_like(out)
out.backward(seed)
""",
)
_example(
    "grid",
    "GRID & FOLD",
    """
img = torch.arange(9.).reshape(1, 1, 3, 3)
patches = F.unfold(img, 2)
summed = F.fold(patches, (3, 3), 2)
grid = torch.tensor([[[[-0.6, 0.1], [0.4, -0.4]], [[1., 0.], [-1.5, 1.3]]]])
samples = F.grid_sample(img, grid, padding_mode="reflection", align_corners=False)
""",
)
_example(
    "binary",
    "SEARCH & MASK",
    """
p = torch.tensor([0.15, 0.80, 0.30, 0.62],requires_grad=True)
target = torch.tensor([0.,1.,0.,1.])
boundaries = torch.tensor([0.2, 0.5, 0.7])
buckets = torch.bucketize(p, boundaries)
ranks = torch.searchsorted(boundaries, p, right=True)
masked = p.masked_scatter(p > 0.5, torch.tensor([0.5, 0.25]))
loss = F.binary_cross_entropy(p,target)
loss.backward()
""",
)
_example(
    "transformer_train",
    "TRANSFORMER TRAIN",
    """
# End-to-end Transformer step: einsum attention -> CE loss -> backward -> AdamW
torch.manual_seed(7)
B, T, C, V = 1, 3, 4, 6
tok = nn.Embedding(V, C)
wq, wk, wv, wo = [nn.Linear(C, C, bias=False) for _ in range(4)]
head = nn.Linear(C, V)
opt = torch.optim.AdamW([*tok.parameters(), *wq.parameters(), *wk.parameters(), *wv.parameters(), *wo.parameters(), *head.parameters()], lr=0.05, foreach=False)
ids = torch.tensor([[1, 2, 4]])
tgt = torch.tensor([[2, 4, 0]])
x = tok(ids)
q, k, v = wq(x), wk(x), wv(x)
scores = torch.einsum("bid,bjd->bij", q, k) / (C ** 0.5)
mask = torch.ones(T, T, dtype=torch.bool).tril()
attn = scores.masked_fill(~mask, -torch.inf).softmax(-1)
h = x + wo(torch.einsum("bij,bjd->bid", attn, v))
logits = head(F.layer_norm(h, (C,)))
loss = F.cross_entropy(logits.view(-1, V), tgt.view(-1))
opt.zero_grad(set_to_none=True)
loss.backward()
opt.step()
""",
)
