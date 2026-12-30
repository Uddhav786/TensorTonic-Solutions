import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    # Write code here
    T = np.array(T, dtype=float)
    points = np.array(points, dtype=float)

    R = T[:3, :3]   # first 3 rows, first 3 columns
    t = T[:3, 3]    # first 3 rows, last column

    return points @ R.T + t