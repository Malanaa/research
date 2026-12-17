"""Standalone forward passes for systems that support elementwise arithmetic.
Pass numpy.tanh or a differentiable tensor tanh as the second argument.
Use float64 for reproducibility. Keep at least float32 for the activation.
"""
import math

def ordinal(x, tanh=math.tanh):
    """The calibrated ordinal unit used in all five ordinary digit folds.
    Gain 0.5. Gaussian reference moments were computed in model.stats.
    The centered numerator is formed before division for numerical stability.
    """
    u = tanh(0.5*x)**2
    mu, sd = 0.6096049404672234, 0.0061371036185337135
    p = (801786-1299480*mu)/1299480
    q = (-238620+254800*mu)/1299480
    r = (83906-7800*mu)/1299480
    return ((p + u*(q+r*u))/sd) / (1 + u*((-490+15*u)/2499))

def band_parameters(low, high):
    """Return nine ordered category scores, a raw threshold and the shape ratio.
    The centered quadratic coefficient b is normalized to one.
    """
    if not 0 < low < high < math.inf:
        raise ValueError('Use finite positive endpoints in increasing order')
    l,h = math.tanh(low)**2, math.tanh(high)**2
    if not 0 < l < h < 1:
        raise ValueError('Endpoints collapse at this precision')
    rho = -(l+h-490/2499*l*h)/(1-15/2499*l*h)
    alpha = (49/24-rho)/(49/24+49/8)
    factor = 1299480**2/8320
    first = alpha*factor/2605080
    last = (1-alpha)*factor/15600
    w = [0.] + [first]*7 + [first+last]
    base = ((1299480-651270)*first + 20*last)/1299480
    return w, base-l*h/(1-15/2499*l*h), rho

def band_margin(x, low, high, tanh=math.tanh):
    """Positive inside the desired band. Smooth margin before hard threshold."""
    band_parameters(low,high)
    l,h = math.tanh(low)**2, math.tanh(high)**2
    u = tanh(x)**2
    return (u-l)*(h-u)/((1-15/2499*l*h)*(1+u*((-490+15*u)/2499)))

if __name__ == '__main__':
    for x in [0., 0.5, 1., 2., 3.]:
        print(x, ordinal(x), band_margin(x,0.4,1.6))
