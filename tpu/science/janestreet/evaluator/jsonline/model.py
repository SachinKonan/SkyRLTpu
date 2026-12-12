"""Model core copied VERBATIM from references/evgenia_aligned.py (lines 18-26, 44-122).

Only the polars-dependent `engineer` and the `Solution` harness are left out, so
this module imports on a bare TPU VM. Do not hand-edit: regenerate with
scripts/regen_model.sh if evgenia_aligned.py ever changes.
"""
from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp

CONFIG = dict(widths=[250,150,150], linear_widths=[], gru_dropout=[0.,0.,0.],
              linear_dropout=[], epochs=8, seed=0, patience=2, lr=.0005,
              online_lr=.0003, adapt=True, sequence_length=968)
RAW=[f'feature_{i:02d}' for i in range(79) if i not in (9,10,11)]
SELECTED=[f'feature_{i:02d}' for i in [6,4,7,36,60,45,56,5,51,19,66,59,54,70,71,72]]
FEATURES=RAW+[f'{c}_diff' for c in SELECTED]+[f'{c}_std' for c in SELECTED]+[f'{c}_market' for c in SELECTED]+['clock']
# Original branch 0 learns responder_10, then 9, 8, 7 (reverse responder order).
TARGETS=['responder_6','target_10','target_9','responder_8','responder_7']
KEYS=['date_id','time_id','symbol_id']

def linear(rng,n,m):
    bound=1/np.sqrt(n)
    return {'w':jnp.asarray(rng.uniform(-bound,bound,(n,m)),dtype=jnp.float32),
            'b':jnp.asarray(rng.uniform(-bound,bound,m),dtype=jnp.float32)}


def parameters(seed,n,config):
    rng=np.random.default_rng(seed);branches=[]
    for _ in range(4):
        layers=[];previous=n
        for width in config['widths']:
            bound=1/np.sqrt(width)
            layers.append({k:jnp.asarray(rng.uniform(-bound,bound,shape),dtype=jnp.float32) for k,shape in
                           [('wx',(previous,3*width)),('wh',(width,3*width)),('bx',(3*width,)),('bh',(3*width,))]})
            previous=width
        heads=[]
        for width in [*config['linear_widths'],1]:heads.append(linear(rng,previous,width));previous=width
        branches.append({'layers':layers,'heads':heads})
    return {'branches':branches,'out':linear(rng,4,1)}


def gru(p,x,h):
    xr,xz,xn=jnp.split(x@p['wx']+p['bx'],3,axis=-1)
    hr,hz,hn=jnp.split(h@p['wh']+p['bh'],3,axis=-1)
    r=jax.nn.sigmoid(xr+hr);z=jax.nn.sigmoid(xz+hz)
    return z*h+(1-z)*jnp.tanh(xn+r*hn)


def hidden_zero(p,n):
    return tuple(tuple(jnp.zeros((n,l['wh'].shape[0]),jnp.float32) for l in b['layers']) for b in p['branches'])


def forward(p,x,mask,hidden,config,key=None):
    """Time-major input; dropout is after each recurrent/hidden dense layer."""
    def step(state,entry):
        values,active,t=entry;states=[];outputs=[]
        for bi,(branch,old) in enumerate(zip(p['branches'],state)):
            z=values;hs=[]
            for li,(layer,previous) in enumerate(zip(branch['layers'],old)):
                h=jnp.where(active[:,None],gru(layer,z,previous),previous);hs.append(h);z=h
                rate=config['gru_dropout'][li]
                if key is not None and rate:
                    k=jax.random.fold_in(key,t*128+bi*16+li)
                    z=jnp.where(jax.random.bernoulli(k,1-rate,z.shape),z/(1-rate),0.)
            for li,layer in enumerate(branch['heads']):
                z=z@layer['w']+layer['b']
                if li<len(branch['heads'])-1:
                    z=jax.nn.relu(z);rate=config['linear_dropout'][li]
                    if key is not None and rate:
                        k=jax.random.fold_in(key,t*128+bi*16+8+li)
                        z=jnp.where(jax.random.bernoulli(k,1-rate,z.shape),z/(1-rate),0.)
            states.append(tuple(hs));outputs.append(z)
        aux=jnp.concatenate(outputs,axis=-1)
        return tuple(states),jnp.concatenate([aux@p['out']['w']+p['out']['b'],aux],axis=-1)
    return jax.lax.scan(step,hidden,(x,mask,jnp.arange(len(x))))


def loss(p,x,mask,y,w,config,key,online):
    _,out=forward(p,x,mask,hidden_zero(p,x.shape[1]),config,key)
    def main_only():
        return jnp.sum(w*(out[...,0]-y[...,0])**2)/(jnp.sum(w*y[...,0]**2)+1e-38)
    def all_targets():
        values=jnp.sum(w[...,None]*(out-y)**2,axis=(0,1))/(jnp.sum(w[...,None]*y*y,axis=(0,1))+1e-38)
        return jnp.sum(values)
    return jax.lax.cond(online,main_only,all_targets)


def adam_init(p):
    return jnp.array(0),jax.tree_util.tree_map(jnp.zeros_like,p),jax.tree_util.tree_map(jnp.zeros_like,p)


def adam_step(p,g,state,lr):
    t,m,v=state;t=t+1
    norm=jnp.sqrt(sum(jnp.sum(x*x) for x in jax.tree_util.tree_leaves(g)))
    g=jax.tree_util.tree_map(lambda x:x*jnp.minimum(1.,1./(norm+1e-6)),g)
    m=jax.tree_util.tree_map(lambda a,b:.9*a+.1*b,m,g)
    v=jax.tree_util.tree_map(lambda a,b:.999*a+.001*b*b,v,g)
    p=jax.tree_util.tree_map(lambda a,b,c:a*(1-lr*.01)-lr*(b/(1-.9**t))/(jnp.sqrt(c/(1-.999**t))+1e-8),p,m,v)
    return p,(t,m,v)
