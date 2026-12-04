import jax
import jax.numpy as jnp

from mlgate import inject
from mlgate.timing import measure

D_MODEL = 256
HEADS = 4
SEQ = 128
BATCH = 4
VOCAB = 1024


def init_params(key, n_layers):
    keys = jax.random.split(key, n_layers * 4 + 1)

    def weight(k, shape):
        return jax.random.normal(k, shape) * 0.02

    blocks = []
    for i in range(n_layers):
        k = keys[1 + i * 4 : 5 + i * 4]
        blocks.append(
            {
                "qkv": weight(k[0], (D_MODEL, 3 * D_MODEL)),
                "proj": weight(k[1], (D_MODEL, D_MODEL)),
                "up": weight(k[2], (D_MODEL, 4 * D_MODEL)),
                "down": weight(k[3], (4 * D_MODEL, D_MODEL)),
            }
        )
    return {"embed": weight(keys[0], (VOCAB, D_MODEL)), "blocks": blocks}


def layer_norm(x):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / jnp.sqrt(var + 1e-5)


def attention(block, x):
    b, t, d = x.shape
    q, k, v = jnp.split(x @ block["qkv"], 3, axis=-1)

    def split_heads(z):
        return z.reshape(b, t, HEADS, d // HEADS).transpose(0, 2, 1, 3)

    q, k, v = split_heads(q), split_heads(k), split_heads(v)
    scores = q @ k.transpose(0, 1, 3, 2) / jnp.sqrt(d // HEADS)
    mask = jnp.tril(jnp.ones((t, t), dtype=bool))
    weights = jax.nn.softmax(jnp.where(mask, scores, -1e9), axis=-1)
    out = (weights @ v).transpose(0, 2, 1, 3).reshape(b, t, d)
    return out @ block["proj"]


def mlp(block, x):
    return jax.nn.gelu(x @ block["up"]) @ block["down"]


def loss_fn(params, tokens):
    x = params["embed"][tokens]
    for block in params["blocks"]:
        x = x + attention(block, layer_norm(x))
        x = x + mlp(block, layer_norm(x))
    logits = layer_norm(x) @ params["embed"].T
    log_probs = jax.nn.log_softmax(logits[:, :-1])
    targets = tokens[:, 1:]
    picked = jnp.take_along_axis(log_probs, targets[..., None], axis=-1)
    return -picked.mean()


def run():
    n_layers = 8 if inject.has("extra_layers") else 4
    key = jax.random.PRNGKey(0)
    params = init_params(key, n_layers)
    tokens = jax.random.randint(key, (BATCH, SEQ), 0, VOCAB)

    grad_fn = jax.grad(loss_fn)
    if not inject.has("no_jit"):
        grad_fn = jax.jit(grad_fn)

    seconds = measure(lambda: grad_fn(params, tokens), warmup=10, repeats=50)
    return {
        "tokens_per_sec": BATCH * SEQ / seconds,
        "step_latency_ms": seconds * 1000,
    }
