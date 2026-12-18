"""The tiled CUDA kernel's algorithm, written in NumPy so you can step through it.

cuda/matmul.cu runs one thread per output element and loops over tiles. Here
we loop over the same blocks and tiles on the CPU and check the answer equals
A @ B, including sizes that are not a multiple of the tile size (the edge
case the zero-padding in the kernel handles).
"""

import numpy as np
import pytest


def tiled_matmul(A, B, tile):
    n = A.shape[0]
    C = np.zeros((n, n), dtype=np.float64)
    blocks = (n + tile - 1) // tile
    for block_row in range(blocks):  # blockIdx.y
        for block_col in range(blocks):  # blockIdx.x
            acc = np.zeros((tile, tile))  # one `sum` per thread
            for t in range(blocks):  # the loop over tiles
                As = np.zeros((tile, tile))  # __shared__ As
                Bs = np.zeros((tile, tile))  # __shared__ Bs
                for ty in range(tile):
                    for tx in range(tile):
                        row = block_row * tile + ty
                        col = block_col * tile + tx
                        a_col = t * tile + tx
                        b_row = t * tile + ty
                        As[ty, tx] = A[row, a_col] if row < n and a_col < n else 0.0
                        Bs[ty, tx] = B[b_row, col] if b_row < n and col < n else 0.0
                acc += As @ Bs  # each thread: sum += As[ty][k] * Bs[k][tx]
            for ty in range(tile):
                for tx in range(tile):
                    row, col = block_row * tile + ty, block_col * tile + tx
                    if row < n and col < n:
                        C[row, col] = acc[ty, tx]
    return C


@pytest.mark.parametrize("n, tile", [(16, 16), (37, 16), (5, 4), (33, 8)])
def test_tiled_matches_numpy(n, tile):
    rng = np.random.default_rng(0)
    A = rng.uniform(-1, 1, (n, n))
    B = rng.uniform(-1, 1, (n, n))
    np.testing.assert_allclose(tiled_matmul(A, B, tile), A @ B, atol=1e-12)
