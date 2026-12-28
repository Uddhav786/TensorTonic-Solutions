import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as matrix.
    """
    # Write code here
    matrix = np.array(matrix, dtype=float)
    if(norm_type=="l1"):
        p = np.sum(np.abs(matrix),axis=axis,keepdims=True)
        p = np.where(p == 0, 1, p)
        return matrix/p
    elif(norm_type=="max"):
        p = np.max(np.abs(matrix),axis=axis,keepdims=True)
        p = np.where(p == 0, 1, p)
        return matrix/p
    else:
        p = np.sqrt(np.sum(np.square(matrix),axis=axis,keepdims=True))
        p = np.where(p == 0, 1, p)
        return matrix/p
        
    