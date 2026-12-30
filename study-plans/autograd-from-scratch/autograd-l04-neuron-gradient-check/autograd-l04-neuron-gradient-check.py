import torch

def neuron_gradient_check(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, h: float) -> tuple:
    """
    Returns five tensors: analytic/numerical weight gradients, analytic/numerical bias gradients, maximum error.
    """
    inputs,weights,bias,h = [torch.as_tensor(x, dtype=torch.float64) for x in (inputs,weights,bias,h)]
    t2 = 0
    t=0
    t1=0
    weight_ana = torch.zeros_like(weights)
    g = torch.zeros_like(weights)
    for i in range(0,len(weights)):
        t=t+ weights[i]*inputs[i]
    p = t+bias
    y = torch.tanh(p)
    for i in range(0,len(weights)):
        weight_ana[i]= (1-y**2)*inputs[i]
    ana_b = 1-y**2
    
    for i in range(len(weights)):
        y1 = torch.tanh(p + h * inputs[i])   # only weight i is nudged
        g[i] = (y1 - y) / h 
    for i in range(0,len(weights)):
        t2 = t2+(weights[i])*inputs[i]
    p3 = t2 + bias + h
    y3 = torch.tanh(p3)
    g_b= (y3-y)/h
    n=0
    m = torch.abs(ana_b - g_b)
    for i in range(len(weights)):
        m = max(m, torch.abs(weight_ana[i] - g[i]))
    return weight_ana,g,ana_b,g_b,m