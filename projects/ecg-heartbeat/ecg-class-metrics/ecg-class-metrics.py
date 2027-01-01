import torch


def per_class_metrics(predicted: torch.Tensor, truth: torch.Tensor, num_classes: int) -> dict:
    """
    Returns {"confusion", "sensitivity", "precision"} as Python lists.
    """
    matrix = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for t,p in zip(truth,predicted):
        matrix[t,p]+=1
    correct = matrix.diag()
    row_total = matrix.sum(dim=1)    
    column_total = matrix.sum(dim=0)
    sensitivity = correct / row_total.clamp(min=1)
    precision = correct / column_total.clamp(min=1)
    return {
    "confusion": matrix.tolist(),
    "sensitivity": sensitivity.tolist(),
    "precision": precision.tolist(),                   # 5.
}
""" c0 c1 c2     [0,0,1,1,0] - pred
                 [0,1,1,0,0]
  c0 2  1  0
  c1 1  1  0
  c2 0   0     
  predicted       """
