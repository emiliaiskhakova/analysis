import numpy as np
from scipy.stats import binom, poisson

# There should be no main() in this file!!!
# Nothing should start running when you import this file somewhere.
# You may add other supporting functions to this file.
#
# Important rules:
# 1) Function pa_bc must return tensor which has dimensions (#a x #b x #c),
#    where #v is a number of different values of the variable v.
#    For input variables #v = how many input values of this variable you give to the function.
#    For output variables #v = number of all possible values of this variable.
#    Ex. for pb_a: #b = bmax-bmin+1,   #a is arbitrary.
# 2) Random variables in function names must be written in alphabetic order
#    e.g. pda_cb is an improper function name (pad_bc must be used instead)
# 3) Single dimension must be explicitly stated:
#    if you give only one value of a variable a to the function pb_a, i.e. #a=1,
#    then the function pb_a must return tensor of shape (#b, 1), not (#b,).
#
# The format of all the functions for distributions is the following:
# Inputs:
# params - dictionary with keys 'amin', 'amax', 'bmin', 'bmax', 'p1', 'p2', 'p3'
# model - model number, number from 1 to 4
# all other parameters - values of the conditions (variables a, b, c, d).
#                        Numpy vectors of size (k,), where k is an arbitrary number.
#                        For variant 3: c and d must be numpy arrays of size (k,N),
#                        where N is a number of lectures.
# Outputs:
# prob, val
# prob - probabilities for different values of the output variable with different input conditions
#        prob[i,...] = p(v=val[i]|...)
# val - support of a distribution, numpy vector of size (#v,) for variable v
#
# Example 1:
#    Function pc_ab - distribution p(c|a,b)
#    Input: a of size (k_a,) and b of size (k_b,)
#    Result: prob of size (cmax-cmin+1,k_a,k_b), val of size (cmax-cmin+1,)
#
# Example 2 (for variant 3):
#    Function pb_ad - distribution p(b|a,d_1,...,d_N)
#    Input: a of size (k_a,) and d of size (k_d,N)
#    Result: prob of size (bmax-bmin+1,k_a,k_d), val of size (bmax-bmin+1,)
#
# The format the generation function from variant 3 is the following:
# Inputs:
# N - how many points to generate
# all other inputs have the same format as earlier
# Outputs:
# d - generated values of d, numpy array of size (N,#a,#b)

# In variant 1 the following functions are required:


def pa(params, model):
    n = params["amax"] - params["amin"] + 1
    val = np.arange(params["amin"], params["amax"] + 1)
    prob = np.array([1 / n] * n)
    return prob, val


def pb(params, model):
    n = params["bmax"] - params["bmin"] + 1
    val = np.arange(params["bmin"], params["bmax"] + 1)
    prob = np.array([1 / n] * n)
    return prob, val


def pc(params, model):
    a = np.arange(params['amin'], params['amax'] + 1)
    b = np.arange(params['bmin'], params['bmax'] + 1)
    prob, val = pc_ab(a, b, params, model)
    prob = prob.sum((1, 2)) * (1 / (params["amax"] - params["amin"] + 1)) * (1 / (params["bmax"] - params["bmin"] + 1))
    return prob, val


def pd(params, model):
    c = np.arange(params['amax'] + params['bmax'] + 1)
    probd_c, val = pd_c(c, params, model)
    prob_c, _ = pc(params, model)
    prob = (probd_c * prob_c).sum(1)
    return prob, val


def pc_a(a, params, model):
    b = np.arange(params['bmin'], params['bmax'] + 1)
    prob, val = pc_ab(a, b, params, model)
    prob = prob.sum(2) * (1 / (params["bmax"] - params["bmin"] + 1))
    return prob, val


def pc_b(b, params, model):
    a = np.arange(params['amin'], params['amax'] + 1)
    prob, val = pc_ab(a, b, params, model)
    prob = prob.sum(1) * (1 / (params["amax"] - params["amin"] + 1))
    return prob, val


def pc_d(d, params, model):
    probc, val = pc(params, model)
    probd_c, _ = pd_c(val, params, model)
    prob = probd_c[d, :] * probc
    probd = prob.sum(1)
    # probd[np.where(probd == 0)] += 1e-12
    prob /= probd.reshape((-1, 1))
    return prob.T, val


def pd_c(c, params, model):
    val = np.arange(2 * (params['amax'] + params['bmax']) + 1)
    prob = binom.pmf(val.reshape((-1, 1)) - c, c, params['p3'])
    return prob, val


def pc_ab(a, b, params, model):
    val = np.arange(params['amax'] + params['bmax'] + 1)

    if model == 1:
        bina = binom.pmf(val.reshape((-1, 1)), a, params['p1'])
        binb = binom.pmf(val.reshape((-1, 1)), b, params['p2'])
        prob = np.zeros((val.shape[0], a.shape[0], b.shape[0]))
        for i in val:
            prob[i, :, :] = bina[:i + 1].T @ binb[:i + 1][::-1]
    elif model == 2:
        mu = a.reshape((-1, 1)) * params["p1"] + b * params["p2"]
        prob = poisson.pmf(val.reshape((-1, 1, 1)), mu=mu)
    return prob, val


def pc_abd(a, b, d, params, model):
    probc_ab, val = pc_ab(a, b, params, model)
    probd_c, _ = pd_c(val, params, model)
    prob = np.einsum('ij,jkl->ijkl', probd_c[d], probc_ab)
    prob = prob.transpose((1, 2, 3, 0))
    den = np.expand_dims(prob.sum(0), 0)
    prob = prob * (1 / den)
    return prob, val
