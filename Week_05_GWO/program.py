print("Name: Arushi Dhar")
print("USN: 1BF24CS064")
print("Application: Image Processing - Grayscale Image Segmentation")
import numpy as np
import matplotlib.pyplot as plt
from skimage import data
rng = np.random.default_rng(64)
img = data.camera()  # real sample grayscale photograph
hist = np.bincount(img.ravel(),minlength=256).astype(float)
levels = np.arange(256)
def fitness(t):
    t = int(t); a,b = hist[:t+1],hist[t+1:]
    wa,wb = a.sum(),b.sum()
    if not wa or not wb: return np.inf
    ma = a@levels[:t+1]/wa; mb = b@levels[t+1:]/wb
    return -(wa*wb/img.size**2)*(ma-mb)**2
wolves = rng.uniform(0,255,20); best = min(wolves,key=fitness)
for i in range(60):
    leaders = sorted(wolves,key=fitness)[:3]; a = 2-2*i/60
    wolves = np.clip(np.mean([l-(2*a*rng.random(20)-a)*
        abs(2*rng.random(20)*l-wolves) for l in leaders],axis=0),0,255)
    candidate = min(wolves,key=fitness)
    if fitness(candidate)<fitness(best): best=candidate
threshold = int(best); mask = img>threshold
print('Image: skimage.data.camera()')
print('Image dimensions:',img.shape)
print('Optimal threshold:',threshold)
print('Foreground pixels:',int(mask.sum()))
fig,ax=plt.subplots(1,2)
ax[0].imshow(img,cmap='gray'); ax[0].set_title('Original')
ax[1].imshow(mask,cmap='gray'); ax[1].set_title('Segmented')
for q in ax: q.axis('off')
plt.tight_layout(); plt.show()
