#!/usr/bin/env python3
"""Evaluate DINOv2 clusters on shared cosine-distance space and stratified resamples."""
from pathlib import Path
from itertools import combinations
import argparse
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score, silhouette_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--results-dir',required=True,type=Path); ap.add_argument('--trials',default=20,type=int); args=ap.parse_args(); out=args.results_dir
    X=np.load(out/'features.npy',allow_pickle=False); df=pd.read_csv(out/'results.csv'); assert len(X)==len(df)
    sources=df.image.str.rsplit('_',n=1).str[0].to_numpy(); groups=[np.flatnonzero(sources==s) for s in np.unique(sources)]; dim=min(8,len(X)-1,X.shape[1]); Z=PCA(n_components=dim,random_state=42).fit_transform(X)
    def estimator(kind,k,seed):
        return KMeans(n_clusters=k,n_init=20,random_state=seed) if kind=='K-means' else GaussianMixture(n_components=k,covariance_type='diag',n_init=3,reg_covar=1e-5,random_state=seed)
    rows=[]; pairs=[]
    for k in range(2,7):
        labels_by_method={}
        for kind in ['K-means','GMM']:
            labels=estimator(kind,k,42).fit_predict(Z); labels_by_method[kind]=labels
            preds=[]
            for seed in range(args.trials):
                rng=np.random.default_rng(seed); inds=np.concatenate([rng.choice(g,size=max(1,int(.8*len(g))),replace=False) for g in groups]); reducer=PCA(n_components=dim,random_state=seed).fit(X[inds]); model=estimator(kind,k,seed).fit(reducer.transform(X[inds])); preds.append(model.predict(reducer.transform(X)))
            ari=np.array([adjusted_rand_score(a,b) for a,b in combinations(preds,2)])
            n=len(np.unique(labels)); counts=np.bincount(labels,minlength=k)
            rows.append({'method':kind,'k':k,'effective_clusters':n,'silhouette_pca':silhouette_score(Z,labels) if 1<n<len(X) else np.nan,'silhouette_embedding_cosine':silhouette_score(X,labels,metric='cosine') if 1<n<len(X) else np.nan,'stability_mean_pairwise_ari':ari.mean(),'stability_sd':ari.std(),'source_video_AMI':adjusted_mutual_info_score(sources,labels),'group_sizes':' / '.join(map(str,counts))})
        pairs.append({'k':k,'between_methods_ari':adjusted_rand_score(labels_by_method['K-means'],labels_by_method['GMM'])})
    results=pd.DataFrame(rows); results.to_csv(out/'cluster_stability.csv',index=False); pd.DataFrame(pairs).to_csv(out/'method_agreement.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout='constrained'); colors={'K-means':'#126782','GMM':'#d97727'}
    for method,g in results.groupby('method',sort=False):
        axs[0].plot(g.k,g.silhouette_embedding_cosine,'o-',label=method,color=colors[method],lw=2); axs[1].errorbar(g.k,g.stability_mean_pairwise_ari,yerr=g.stability_sd,fmt='o-',capsize=3,label=method,color=colors[method],lw=2)
    for ax in axs: ax.set_xticks(range(2,7)); ax.set_xlabel('Number of clusters (K)'); ax.grid(alpha=.18); ax.legend(); ax.axhline(0,c='gray',lw=.6)
    axs[0].set_ylabel('Silhouette score (cosine)'); axs[0].set_title('Separation in full 384-D embeddings'); axs[1].set_ylabel('Pairwise ARI (mean ± SD)'); axs[1].set_title('Stability across stratified resamples'); axs[1].set_ylim(-.12,1.08); fig.suptitle(f'DINOv2 | {len(df)} images, {args.trials} × 80% within-video resamples',fontsize=14,weight='bold'); fig.savefig(out/'cluster_stability.png',dpi=180); plt.close(fig); print(results.to_string(index=False)); print(pd.DataFrame(pairs).to_string(index=False))
if __name__=='__main__': main()
