"""Compare DINOv2 patch embeddings across six video frames using a shared PCA."""
from pathlib import Path
import argparse
import torch
import numpy as np
from PIL import Image, ImageOps
from torchvision.transforms import ToTensor, Normalize
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--input',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
a = parser.parse_args()
groups = {}
for path in sorted(a.input.glob('IMG_*.jpg')):
    groups.setdefault(path.stem.rsplit('_',1)[0], []).append(path)
if not groups:
    raise SystemExit('No IMG_*.jpg files found')
paths = [files[len(files)//2] for files in groups.values()]
a.output.mkdir(exist_ok=True,parents=True)
model = torch.hub.load('facebookresearch/dinov2','dinov2_vits14',trust_repo=True).eval()
norm = Normalize((.485,.456,.406),(.229,.224,.225))
images, tokens = [], []
with torch.inference_mode():
    for path in paths:
        with Image.open(path) as source:
            im = ImageOps.exif_transpose(source).convert('RGB')
            if abs(im.width/im.height-16/9)>.01:
                raise ValueError('Expected 16:9 landscape frames')
            im = im.resize((672,378),Image.Resampling.LANCZOS)
        images.append(im)
        x = norm(ToTensor()(im))[None]
        t = model.forward_features(x)['x_norm_patchtokens'][0]
        tokens.append(torch.nn.functional.normalize(t,dim=-1).numpy())
        print(path.name, t.shape,flush=True)
features = np.stack(tokens).reshape(len(paths),27,48,384)
pca = PCA(n_components=3,random_state=42)
scores = pca.fit_transform(features.reshape(-1,384))
low,high = np.percentile(scores,[2,98],axis=0)
maps = np.clip((scores-low)/np.maximum(high-low,1e-8),0,1).reshape(len(paths),27,48,3)
np.savez_compressed(a.output/'patch_maps.npz',filenames=[p.name for p in paths],
    rgb=maps,components=pca.components_,mean=pca.mean_,low=low,high=high,
    variance=pca.explained_variance_ratio_)
np.save(a.output/'patch_embeddings.npy',features)
print(pca.explained_variance_ratio_)
fig,axes = plt.subplots(len(paths),2,figsize=(10,2.68*len(paths)+.6),squeeze=False)
for i,(im,m) in enumerate(zip(images,maps)):
    for ax,data in zip(axes[i],[im,m]):
        ax.imshow(data,interpolation='nearest')
        ax.axis('off')
    axes[i,0].text(.02,.04,paths[i].stem,transform=axes[i,0].transAxes,
        color='white',fontsize=9,bbox=dict(facecolor='black',alpha=.7,edgecolor='none'))
axes[0,0].set_title('Taipei intersection  /  video frames',loc='left')
axes[0,1].set_title('DINOv2  /  shared PCA colors',loc='left')
fig.subplots_adjust(left=.02,right=.98,top=.965,bottom=.03,hspace=.04,wspace=.025)
fig.text(.02,.009,'48 × 27 patches per frame   •   RGB encodes three principal components. Colors have no assigned class labels.')
fig.savefig(a.output/'patch_comparison.png',dpi=150)
