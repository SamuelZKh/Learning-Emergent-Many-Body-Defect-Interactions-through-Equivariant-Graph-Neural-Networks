# =============================================================================
# src/loss.py
#
# Pipeline stage : 0 Library
# Paper use      : Loss helpers (imported by the trainer)
# Imported by    : scripts/train_GNN2_conc.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
from jax import numpy as jnp

def displacement_loss(predicted: jnp.ndarray, actual: jnp.ndarray) -> jnp.ndarray:
    """
    Computes the loss based on the displacement between predicted and actual displacements.
    
    Args:
        predicted (jnp.ndarray): Predicted displacements (interaction forces).
        actual (jnp.ndarray): Actual displacements (ground truth interaction forces).
        
    Returns:
        jnp.ndarray: Computed loss value.
    """
    return jnp.mean(jnp.square(predicted - actual))  # Mean Squared Error (MSE) as loss function


def masked_displacement_loss(predicted: jnp.ndarray, actual: jnp.ndarray,
                              validity_mask: jnp.ndarray) -> jnp.ndarray:
    """MSE loss that ignores invalid (annihilated) particles.

    Args:
        predicted: (N, dim) predicted forces.
        actual: (N, dim) ground-truth forces.
        validity_mask: (N,) float mask — 1.0 for valid, 0.0 for invalid.

    Returns:
        Scalar MSE over valid particles only.
    """
    sq_err = jnp.sum(jnp.square(predicted - actual), axis=-1)  # (N,)
    masked_err = sq_err * validity_mask
    return jnp.sum(masked_err) / (jnp.sum(validity_mask) + 1e-8)


def species_balanced_loss(predicted: jnp.ndarray, actual: jnp.ndarray,
                          types: jnp.ndarray, validity_mask: jnp.ndarray,
                          n_species: int = 2) -> jnp.ndarray:
    """MSE balanced across particle types so minority species aren't ignored.

    Computes per-type MSE and averages them, ensuring each species
    contributes equally regardless of population.

    Args:
        predicted: (N, dim) predicted forces.
        actual: (N, dim) ground-truth forces.
        types: (N,) integer species labels (0, 1, ...).
        validity_mask: (N,) float mask — 1.0 for valid particles.
        n_species: number of distinct species.

    Returns:
        Scalar balanced MSE.
    """
    sq_err = jnp.sum(jnp.square(predicted - actual), axis=-1)  # (N,)
    sq_err = sq_err * validity_mask

    total_loss = jnp.float32(0.0)
    for s in range(n_species):
        type_mask = (types == s).astype(jnp.float32) * validity_mask
        count = jnp.maximum(jnp.sum(type_mask), 1.0)
        type_loss = jnp.sum(sq_err * type_mask) / count
        total_loss = total_loss + type_loss

    return total_loss / n_species


def newton3_loss(edge_forces: jnp.ndarray, senders: jnp.ndarray,
                 receivers: jnp.ndarray, edge_mask: jnp.ndarray,
                 num_nodes: int) -> jnp.ndarray:
    """Penalise violation of Newton's 3rd law: f_{j→i} should equal -f_{i→j}.

    For each directed edge (j→i), finds the reverse edge (i→j) and
    computes MSE between f_{j→i} and -f_{i→j}.

    Args:
        edge_forces: (E, dim) per-edge force vectors.
        senders: (E,) sender indices.
        receivers: (E,) receiver indices.
        edge_mask: (E,) float mask — 1.0 for real edges.
        num_nodes: number of nodes N.

    Returns: 
        Scalar Newton's 3rd law violation loss.
    """
    # Build lookup table: edge_lookup[i, j] = edge_index for edge i→j
    num_edges = senders.shape[0]
    edge_lookup = jnp.zeros((num_nodes, num_nodes), dtype=jnp.int32)
    edge_lookup = edge_lookup.at[senders, receivers].set(jnp.arange(num_edges, dtype=jnp.int32))

    # For each edge k = (s→r), find reverse edge (r→s)
    reverse_idx = edge_lookup[receivers, senders]  # (E,)
    reverse_forces = edge_forces[reverse_idx]  # (E, dim)

    # f_{s→r} should equal -f_{r→s}
    violation = jnp.sum(jnp.square(edge_forces + reverse_forces), axis=-1)  # (E,)
    violation = violation * edge_mask

    return jnp.sum(violation) / (jnp.sum(edge_mask) + 1e-8)


def defect_count_loss(pred_counts: jnp.ndarray, gt_counts: jnp.ndarray,
                      n_species: int = 3) -> jnp.ndarray:
    """MSE between predicted and ground-truth defect count trajectories.

    Computes per-species MSE and averages them so each species
    contributes equally regardless of absolute count magnitude.

    Args:
        pred_counts: (T, n_species) predicted defect counts per frame.
        gt_counts: (T, n_species) ground-truth defect counts per frame.
        n_species: number of distinct species.

    Returns:
        Scalar species-balanced MSE over the count trajectories.
    """
    total_loss = jnp.float32(0.0)
    for s in range(n_species):
        # Normalise by the mean GT count for this species to make the
        # scale comparable across species with very different populations.
        gt_scale = jnp.maximum(jnp.mean(gt_counts[:, s]), 1.0)
        species_mse = jnp.mean(jnp.square(
            (pred_counts[:, s] - gt_counts[:, s]) / gt_scale))
        total_loss = total_loss + species_mse
    return total_loss / n_species