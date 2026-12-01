from scipy.stats import binom, poisson
import numpy as np
ans = 0
for c in 'emiliaishakova':
    ans += ord(c) - ord('a')
    print(ord(c))

print(ans % 3 + 1)

abc = 'abcdefghijklmnopqrstuvwxyz'
name = input('What is your name?\n')
letter_indices = [abc.index(l) for l in name.lower() if l in abc]
variant = 1 + sum(letter_indices) % 3
print('It\'s %d variant' % variant)

print(poisson.pmf(np.array([1, 2, 3, 4]).reshape((-1, 1, 1)), mu=[[1], [2], [4]]))
