print("Name: Arushi Dhar")
print("USN: 1BF24CS064")
print("Application: Data Packet Optimization")
import numpy as np
import matplotlib.pyplot as plt
rng = np.random.default_rng(64)
names = ['Source','A','B','C','D','E','F','G','Destination']
xy = np.array([(0,5),(2,8),(2,2),(5,9),(5,5),
               (5,1),(8,8),(8,2),(10,5)])
W = np.linalg.norm(xy[:,None]-xy[None,:],axis=2)
# Links within 5 coordinate units, including S-D and D-T.
W[W>5] = 0; tau = np.ones_like(W)
best = (float('inf'), [])
for _ in range(60):
    tau *= .8
    for ant in range(20):
        path = [0]; cost = 0
        while path[-1]!=8:
            a = path[-1]
            opts = [j for j in range(9) if W[a,j]>0 and j not in path]
            if not opts: break
            p = np.array([tau[a,j]/W[a,j]**2 for j in opts])
            b = rng.choice(opts,p=p/p.sum())
            cost += W[a,b]; path.append(b)
        if path[-1]==8:
            if cost<best[0]: best = (cost,path)
            for a,b in zip(path,path[1:]): tau[a,b] += 1/cost
for name,point in zip(names,xy): print(name, tuple(map(int,point)))
print('Route:', ' -> '.join(names[i] for i in best[1]))
print(f'Cost: {best[0]:.2f}')
for a,b in zip(*np.where(np.triu(W)>0)):
    plt.plot(*xy[[a,b]].T,color='gray',alpha=.35)
plt.plot(*xy[best[1]].T,'ro-',lw=2)
plt.scatter(*xy.T)
for n,(x,y) in zip(names,xy): plt.annotate(n,(x,y),xytext=(3,5),textcoords='offset points')
plt.title('ACO packet route'); plt.axis('equal'); plt.tight_layout(); plt.show()
