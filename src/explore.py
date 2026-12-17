#!/usr/bin/env python3
"""DINOv2 frozen-image embedding exploration. Run from any directory."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import torch
from torchvision import transforms
from PIL import Image, ImageOps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'data/images')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs')
    parser.add_argument('--device', choices=['auto','cpu','mps','cuda'], default='auto')
    parser.add_argument('--clusters', type=int, default=3)
    args=parser.parse_args()
    if not args.input.is_dir(): raise SystemExit(f'Missing image folder: {args.input}')
    paths=sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png'} and not p.name.startswith('.'))
    if len(paths)<6 or not 2<=args.clusters<len(paths): raise SystemExit('Prepare at least 6 images and choose 2 <= clusters < image count.')
    args.output.mkdir(parents=True,exist_ok=True)
    device=args.device
    if device=='auto': device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f'{len(paths)} images; device={device}',flush=True)
    model=torch.hub.load('facebookresearch/dinov2','dinov2_vits14',trust_repo=True).to(device).eval()
    transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize(mean=(.485,.456,.406),std=(.229,.224,.225))])
    features=[]
    with torch.inference_mode():
        for i,path in enumerate(paths,1):
            with Image.open(path) as im: image=ImageOps.pad(ImageOps.exif_transpose(im).convert('RGB'),(224,224))
            features.append(model(transform(image)[None].to(device)).detach().cpu().float().numpy()[0])
            print(f'[{i}/{len(paths)}] {path.name}',flush=True)
    X=normalize(np.asarray(features)); np.save(args.output/'features.npy',X)
    pca=PCA(n_components=min(8,max(2,len(paths)//5),len(paths)-1)); Z=pca.fit_transform(X)
    km=KMeans(n_clusters=args.clusters,n_init=20,random_state=42); kl=km.fit_predict(Z)
    gm=GaussianMixture(n_components=args.clusters,covariance_type='diag',reg_covar=1e-5,random_state=42); gl=gm.fit_predict(Z); probs=gm.predict_proba(Z)
    df=pd.DataFrame({'image':[p.name for p in paths],'PC1':Z[:,0],'PC2':Z[:,1],'KMeans':kl,'GMM':gl,'GMM_membership_max':probs.max(axis=1),'GMM_log_likelihood':gm.score_samples(Z)})
    df.to_csv(args.output/'results.csv',index=False)
    metrics={}
    for name,l in [('KMeans',kl),('GMM',gl)]: metrics[name]={'silhouette_score':float(silhouette_score(Z,l)) if 1<len(np.unique(l))<len(Z) else None,'group_sizes':{str(i):int((l==i).sum()) for i in range(args.clusters)}}
    (args.output/'metrics.json').write_text(json.dumps({'image_count':len(paths),'embedding_dimension':X.shape[1],'pca_components':Z.shape[1],'pca_explained_variance_ratio':pca.explained_variance_ratio_.tolist(),'clustering':metrics},indent=2))
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for ax,l,name in zip(axs,[kl,gl],['K-means','Gaussian mixture model']):
        for c in np.unique(l):
            mask=l==c; ax.scatter(Z[mask,0],Z[mask,1],s=55,label=f'Cluster {c+1}')
        if len(paths)<=30:
            for i,pt in enumerate(Z): ax.annotate(str(i+1),pt[:2],xytext=(4,3),textcoords='offset points',fontsize=8)
        ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})',title=name); ax.legend(fontsize=9)
    fig.suptitle('DINOv2 traffic scene embeddings | exploratory clusters'); fig.savefig(args.output/'clustering.png',dpi=180); plt.close(fig)
    # Up to 6 images closest to each cluster center, for manual interpretation.
    for labels,centers,name in [(kl,km.cluster_centers_,'kmeans'),(gl,gm.means_,'gmm')]:
        ncol=6; fig,axs=plt.subplots(args.clusters,ncol,figsize=(13,2.6*args.clusters),squeeze=False,layout='constrained')
        for c in range(args.clusters):
            members=np.flatnonzero(labels==c); members=members[np.argsort(np.linalg.norm(Z[members]-centers[c],axis=1))][:ncol]
            for ax in axs[c]: ax.axis('off')
            for j,i in enumerate(members):
                with Image.open(paths[i]) as im: axs[c,j].imshow(ImageOps.exif_transpose(im).convert('RGB'))
                axs[c,j].set_title(f'{i+1}: {paths[i].stem}',fontsize=8)
            axs[c,0].text(-.03,.5,f'C{c+1} ({int((labels==c).sum())})',rotation=90,ha='right',va='center',transform=axs[c,0].transAxes,fontsize=10)
        fig.suptitle(f'{name.upper()} | Representative images by cluster'); fig.savefig(args.output/f'{name}_gallery.png',dpi=150); plt.close(fig)
    print('Saved:',args.output,flush=True); print(json.dumps(metrics,indent=2))

if __name__=='__main__': main()
