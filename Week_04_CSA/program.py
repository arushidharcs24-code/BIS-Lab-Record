print("Name: Arushi Dhar")
print("USN: 1BF24CS064")
print("Application: Network Routing")
import numpy as np
import matplotlib.pyplot as plt
rng = np.random.default_rng(64)
# Undirected weighted graph transcribed from the notebook.
edges = [('A','B',4),('A','C',3),('B','D',5),('B','E',12),
         ('C','D',7),('C','F',10),('D','E',2),('D','F',2),
         ('F','G',3),('E','G',5),('E','H',8),('G','H',4)]
W = np.zeros((8,8)); names = 'ABCDEFGH'
for a,b,w in edges: W[names.index(a),names.index(b)] = W[names.index(b),names.index(a)] = w
def route(x):
    path = [0]
    while path[-1]!=7:
        opts = [j for j in range(8) if W[path[-1],j] and j not in path]
        if not opts: return 1e6,path
        path.append(min(opts,key=lambda j:x[j]))
    return sum(W[a,b] for a,b in zip(path,path[1:])),path
nests = rng.normal(size=(30,8))
best = min(nests,key=lambda x:route(x)[0]).copy()
for _ in range(100):
    for i in range(len(nests)):
        levy = rng.normal(size=8)/(abs(rng.normal(size=8))+1e-9)**(1/1.5)
        x = nests[i]+.1*levy
        if route(x)[0]<route(nests[i])[0]: nests[i]=x
    for i in rng.choice(len(nests),7,replace=False): nests[i]=rng.normal(size=8)
    candidate = min(nests,key=lambda x:route(x)[0])
    if route(candidate)[0]<route(best)[0]: best=candidate.copy()
cost,path = route(best)
print('Best route:', ' -> '.join(names[i] for i in path))
print('Cost:', int(cost))
xy = np.array([(2,4),(4,3),(0,3),(2,2),(5,1),(0,1),(3,0),(6,0)])
for a,b,w in edges:
    p,q=xy[names.index(a)],xy[names.index(b)]
    plt.plot(*np.array([p,q]).T,color='gray'); plt.text(*((p+q)/2),str(w))
plt.plot(*xy[path].T,'ro-',lw=2)
for n,(x,y) in zip(names,xy): plt.annotate(n,(x,y),xytext=(3,5),textcoords='offset points')
plt.title('Cuckoo Search route'); plt.axis('off'); plt.show()
