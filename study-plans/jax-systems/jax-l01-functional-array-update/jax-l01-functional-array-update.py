import jax
import jax.numpy as jnp

def weighted_histogram(counts: jax.Array, indices: jax.Array, weights: jax.Array) -> jax.Array:
    """
    Returns a new float32 array of shape (K,) holding counts plus every weight added into the bin named by its index, with out-of-range indices ignored.
    """
    K = counts.shape[0]
    # Negative indices wrap around in JAX, so move them past the end, where they get dropped.
    safe = jnp.where(indices < 0, K, indices)
    return counts.at[safe].add(weights, mode="drop")
