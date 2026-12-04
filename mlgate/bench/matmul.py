import jax
import jax.numpy as jnp

from mlgate import inject
from mlgate.timing import measure

SIZE = 2048


def run():
    key_a, key_b = jax.random.split(jax.random.PRNGKey(0))
    a = jax.random.normal(key_a, (SIZE, SIZE), dtype=jnp.float32)
    b = jax.random.normal(key_b, (SIZE, SIZE), dtype=jnp.float32) / SIZE**0.5
    extra = inject.has("extra_matmul")

    @jax.jit
    def step(x, y):
        out = x @ y
        if extra:
            out = out @ y
        return out

    seconds = measure(lambda: step(a, b))
    flops = 2 * SIZE**3
    return {
        "tflops": flops / seconds / 1e12,
        "latency_ms": seconds * 1000,
    }
