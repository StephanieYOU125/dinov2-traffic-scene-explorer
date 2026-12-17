#!/usr/bin/env python3
"""Export all K-means labels and four representative images for each of five groups."""
from pathlib import Path
import argparse
import numpy as np,pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from PIL import Image,ImageOps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(description=__doc__); p.add_argument('--results-dir',required=True,type=Path); p.add_argument('--image-dir',required=True,type=Path); a=p.parse_args(); out=a.results_dir
X=np.load(out/'features.npy',allow_pickle=False); df=pd.read_csv(out/'results.csv'); Z=PCA(n_components=min(8,len(X)-1),random_state=42).fit_transform(X); model=KMeans(n_clusters=5,n_init=20,random_state=42).fit(Z); y=model.labels_; df['KMeans5']=y+1; df[['image','KMeans5']].to_csv(out/'kmeans5_labels.csv',index=False)
fig,axs=plt.subplots(5,4,figsize=(12,9.6),layout='constrained'); fig.suptitle('K-means K = 5 | Representative images from 120 frames',weight='bold',fontsize=16)
for c in range(5):
 members=np.where(y==c)[0]; near=members[np.argsort(np.linalg.norm(Z[members]-model.cluster_centers_[c],axis=1))[:4]]
 for ax,i in zip(axs[c],near):
  with Image.open(a.image_dir/df.image[i]) as im: ax.imshow(ImageOps.exif_transpose(im).convert('RGB'))
  ax.set_title(df.image[i].replace('.jpg',''),fontsize=8); ax.axis('off')
 axs[c,0].text(-.025,.5,f'C{c+1} | n={len(members)}',rotation=90,transform=axs[c,0].transAxes,ha='right',va='center',weight='bold',fontsize=10)
fig.savefig(out/'kmeans5_gallery.png',dpi=130); plt.close(fig)
print(pd.crosstab(y+1,df.image.str.rsplit('_',n=1).str[0]))
