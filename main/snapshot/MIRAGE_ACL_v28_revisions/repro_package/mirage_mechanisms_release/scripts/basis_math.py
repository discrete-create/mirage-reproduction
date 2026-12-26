"""Centered per-head rank-four basis fitted in float64."""
import numpy as np

def fit(moments, side, n, rank):
    sums, products = moments[side]
    mean = sums/n
    values, vectors = np.linalg.eigh(products/n - mean[:, :, None] * mean[:, None, :])
    values = np.maximum(values, 0)
    basis = np.ascontiguousarray(vectors[:, :, -rank:][:, :, ::-1])
    np.testing.assert_allclose(basis.transpose(0,2,1)@basis,
                               np.broadcast_to(np.eye(rank),(len(basis),rank,rank)),atol=1e-9)
    total = values.sum(axis=1)
    retained = np.divide(values[:, -rank:].sum(axis=1), total, out=np.zeros_like(total), where=total > 0)
    return basis, retained
