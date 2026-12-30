import numpy as np

def matrix_inverse(A: list) -> np.ndarray | None:
    n = len(A)
    M = np.concatenate((np.array(A, dtype=float), np.eye(n)), axis=1)

    for col in range(n):
        # 1. find the largest pivot at or below the diagonal
        p = col + np.argmax(np.abs(M[col:, col]))
        if abs(M[p, col]) < 1e-12:
            return None

        # 2. swap it into place
        M[[col, p]] = M[[p, col]]

        # 3. scale the pivot row so the pivot is 1
        M[col] /= M[col, col]

        # 4. clear this column in every other row
        for row in range(n):
            if row != col:
                M[row] -= M[row, col] * M[col]

    return M[:, n:]