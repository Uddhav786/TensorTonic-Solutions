import torch

def dense_layer_forward(inputs: torch.Tensor, weight_matrix: torch.Tensor, biases: torch.Tensor, nonlinear: bool) -> torch.Tensor:
    """
    Returns an output vector in neuron order, preserving input dtype and device.
    """
    p = torch.matmul(weight_matrix,inputs)
    q = torch.add(p,biases)
    a = torch.tanh(q)
    if(nonlinear):
        return a
    else:
        return q

        
        
        
