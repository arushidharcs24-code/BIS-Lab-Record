print("Name: Arushi Dhar")
print("USN: 1BF24CS064")
print("Application: Sphere Function Optimization")
import numpy as np
import matplotlib.pyplot as plt
rng = np.random.default_rng(64)
x = rng.uniform(-5,5,(30,2)); v = np.zeros_like(x)
f = lambda x: np.sum(x*x,axis=-1)
p = x.copy(); g = p[np.argmin(f(p))].copy()
history = []
for i in range(100):
    v = .7*v + 1.5*rng.random(x.shape)*(p-x) + \
        1.5*rng.random(x.shape)*(g-x)
    x += v
    better = f(x)<f(p); p[better]=x[better]
    g = p[np.argmin(f(p))].copy()
    history.append(f(g))
print('Global best position:',g)
print('Minimum fitness:',f(g))
print('Total iterations: 100')
plt.semilogy(history); plt.xlabel('Iterations')
plt.ylabel('Best fitness'); plt.title('PSO convergence')
plt.show()
