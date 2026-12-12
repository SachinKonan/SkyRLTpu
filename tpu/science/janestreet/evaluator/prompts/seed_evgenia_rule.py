import numpy as np

CHANNELS = np.array([1.0, 0.0, 0.0, 0.0, 0.0])       # responder_6 only


def init_memory(params, tools):
    return {}                                          # remembers nothing between days


def adapt(params, memory, day, tools, key):
    loss, grads = tools.loss_and_grad(params, day, CHANNELS, day.weight, key)
    grads = tools.tree.clip_by_global_norm(grads, 1.0)
    state = tools.adamw_init(params)                   # a new optimizer every morning
    params, _ = tools.adamw_step(params, grads, state, lr=3e-4,
                                 b1=0.9, b2=0.999, wd=0.01, eps=1e-8)
    return params, memory
