"""Analytic channel benchmark. u,v,p,c are physical, unscaled outputs."""
import torch
from torch import nn

NU, D, H = 0.01, 0.002, 0.001
NAMES = ('continuity', 'momentum_x', 'momentum_y', 'heat')

def exact(xy):
    x, y = xy.split(1, dim=1)
    return torch.cat([4*y*(1-y), 0*y, -8*NU*x,
                      H*x+(4*H/D)*(y**3/6-y**4/12)], dim=1)

def basic_residual(xy, fields):
    u, v, p, c = fields.split(1, dim=1)
    def grad(f):
        return torch.autograd.grad(f, xy, torch.ones_like(f), create_graph=True)[0].split(1, dim=1)
    def transport(f, k):
        fx, fy = grad(f)
        return u*fx+v*fy-k*(grad(fx)[0]+grad(fy)[1])
    px, py = grad(p)
    return torch.cat([grad(u)[0]+grad(v)[1], transport(u, NU)+px,
                      transport(v, NU)+py, transport(c, D)], dim=1)

def build(kind, device):
    layers = []
    for n in range(4):
        layers.extend([nn.Linear(2 if n==0 else 128,128), nn.SiLU()])
    net = nn.Sequential(*layers,nn.Linear(128,4))
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    if kind == 'basic':
        return net.to(device), basic_residual
    from sympy import symbols, Function
    from physicsnemo.models.mlp.fully_connected import FullyConnected
    from physicsnemo.sym.eq.pde import PDE
    from physicsnemo.sym.eq.phy_informer import PhysicsInformer

    class Channel(PDE):
        def __init__(self):
            self.dim = 2
            x,y = symbols('x y')
            u,v,p,c = [Function(s)(x,y) for s in 'uvpc']
            def transport(f,k):
                return u*f.diff(x)+v*f.diff(y)-k*(f.diff(x,2)+f.diff(y,2))
            self.equations = dict(continuity=u.diff(x)+v.diff(y),
                momentum_x=transport(u,NU)+p.diff(x),
                momentum_y=transport(v,NU)+p.diff(y), heat=transport(c,D))

    other = FullyConnected(in_features=2,out_features=4,layer_size=128,
                           num_layers=4,activation_fn='silu')
    with torch.no_grad():
        for a,b in zip(other.parameters(),net.parameters(),strict=True):
            assert a.shape == b.shape
            a.copy_(b)
    eq = PhysicsInformer(required_outputs=list(NAMES),equations=Channel(),
                         grad_method='autodiff',device=device)
    def residual(xy, fields):
        data = dict(zip('uvpc', fields.split(1, dim=1)))
        out = eq.forward(dict(coordinates=xy, **data))
        return torch.cat([out[k] for k in NAMES],dim=1)
    return other.to(device), residual

