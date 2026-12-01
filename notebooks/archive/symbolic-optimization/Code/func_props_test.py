import sympy as sp
from func_props import FuncProps


x = sp.Symbol('x', real=True)
e = 1 / x + 1 / (x - 5)
cls = FuncProps(e, sp.Interval(7, 100))
cls.get_all_props()

cls.check()
