import numpy as np

def gradient_check_product_chain(
    a: float,
    b: float,
    c: float,
    f: float,
    h: float,
) -> tuple[float, list, list, float]:
    """
    Returns loss, analytic gradients, numerical gradients, and maximum error.
    """
    e=a*b+c
    L = e*f
    e_grad_a = b
    L_grad_a = e_grad_a*f 
    e_grad_b = a
    L_grad_b = e_grad_b*f 
    e_grad_c = 1
    L_grad_c = e_grad_c*f 
    L_grad_f = e
    grad = [L_grad_a,L_grad_b,L_grad_c,L_grad_f]
    e_a = (a+h)*b +c
    L_ana_a = (e_a*f-L)/h
    e_b = (a)*(b+h) +c
    L_ana_b = (e_b*f-L)/h
    e_c = (a)*(b) +c+h
    L_ana_c = (e_c*f-L)/h
    L_ana_f = (e*(f+h)-L)/h
    ana = [L_ana_a,L_ana_b,L_ana_c,L_ana_f]
    n = max(np.abs(L_grad_a -L_ana_a),np.abs(L_grad_b-L_ana_b),np.abs(L_grad_c-L_ana_c),np.abs(L_grad_f-L_ana_f))
    
    return L,grad,ana,n