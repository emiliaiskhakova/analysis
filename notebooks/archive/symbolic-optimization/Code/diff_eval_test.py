from diff_eval import differential_evolution_1d
from conv_diff_eval import conv_differential_evolution_1d
from func_props import FuncProps
import numpy as np
import sympy as sp
from tqdm import tqdm

x = sp.Symbol('x', real=True)

sm = []
conv_sm = []
f = lambda t: t**4 - 12 * t**3 + 47 * t**2 - 60 * t - 20 * np.exp(-t)
bounds = [-1, 7]
interval = sp.Interval(*bounds)
e = x**4 - 12 * x**3 + 47 * x**2 - 60 * x - 20 * sp.exp(-x)
f_prop = FuncProps(e, interval)
f_prop.get_all_props()
f_prop = f_prop.f
print(f_prop)
print(sp.latex(e))
mn = -32.781261
for _ in tqdm(range(100)):
    _, _, tmp = differential_evolution_1d(f, bounds, pop_size=10, true_mn=mn)
    _, _, tmp2 = conv_differential_evolution_1d(f_prop, bounds, pop_size=10, true_mn=mn)
    sm += [tmp]
    conv_sm += [tmp2]
sm = np.array(sm)
conv_sm = np.array(conv_sm)
print("Функция:", f_prop.func)
print("Для обычного алгоритма")
print("Вероятность сходимости:", (1 - np.isnan(sm)).mean())
print("Среднее число операций до сходимости:", np.nanmean(sm))
print("Минимальное число операций до сходимости:", np.nanquantile(sm, 0.05))
print("Максимальное число операций до сходимости:", np.nanquantile(sm, 0.95))
print("Для выпуклого алгоритма")
print("Вероятность сходимости:", (1 - np.isnan(conv_sm)).mean())
print("Среднее число операций до сходимости:", np.nanmean(conv_sm))
print("Минимальное число операций до сходимости:", np.nanquantile(conv_sm, 0.05))
print("Максимальное число операций до сходимости:", np.nanquantile(conv_sm, 0.95))
