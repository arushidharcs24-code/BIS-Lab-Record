print("Name: Arushi Dhar")
print("USN: 1BF24CS064")
print("Application: Engineering Design - Beam Optimization")
import numpy as np
rng = np.random.default_rng(64)
lo, hi, moment, allowable = 7, 18, 9000, 140
size, generations, mutation, crossover = 19, 10, .2, .3
print("Dimensions:", lo, hi, "mm; Moment:", moment, "N mm")
print("Allowable stress:", allowable, "N/mm^2")
print("Population, generations, mutation, crossover:",
      size, generations, mutation, crossover)
def stress(x):
    w, h = x
    return 6 * moment / (w * h**2)
def fitness(x):
    return (stress(x)>allowable, x.prod() if stress(x)<=allowable
            else stress(x))
pop = rng.uniform(lo, hi, (size, 2))
for _ in range(generations):
    elite = sorted(pop, key=fitness)[:5]
    children = [elite[0].copy()]
    while len(children) < size:
        a,b = rng.integers(len(elite), size=2)
        x = elite[a].copy()
        if rng.random() < crossover: x = (x+elite[b])/2
        if rng.random() < mutation: x += rng.normal(0,1,2)
        children.append(np.clip(x,lo,hi))
    pop = np.array(children)
w,h = min(pop,key=fitness)
print("Optimal design result")
print(f"Width: {w:.2f} mm; Height: {h:.2f} mm")
print(f"Cross-sectional area: {w*h:.2f} mm^2")
print(f"Bending stress: {stress([w,h]):.2f} N/mm^2")
