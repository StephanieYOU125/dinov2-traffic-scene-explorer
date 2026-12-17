# DINOv2 Traffic Scene Explorer

**Self-Supervised Visual Representation Learning for Urban Traffic Scenes**

Author: Stephanie YOU

## 1. Project Overview

This project investigates how pretrained DINOv2 visual
representations can be used to explore urban traffic
scenes without manually annotated training data.

The study uses real-world intersection imagery collected
in Taipei, Taiwan, and examines both image-level and
patch-level visual representations.

The long-term objective is to investigate visual feature
association across multiple viewpoints and integration
with 3D reconstruction for autonomous driving and
intelligent transportation applications.

## 2. Research Objectives

- Explore visual similarities between traffic scenes.
- Evaluate unsupervised clustering stability.
- Investigate spatial patterns in patch-level features.
- Explore cross-view correspondence for urban infrastructure.
- Investigate future integration with 3D reconstruction.

## 3. Dataset

| Property | Description |
|---|---|
| Location | Taipei, Taiwan |
| Scene | Urban intersection |
| Source videos | 6 |
| Initial experiment | 18 images |
| Extended experiment | 120 images |
| Patch-level experiment | 6 images |
| Manual training annotations | None |

## 4. Methodology

- DINOv2 (ViT-S/14)
- Visual feature extraction
- Principal Component Analysis (PCA)
- K-means clustering
- Gaussian Mixture Model (GMM)
- Silhouette score
- Adjusted Rand Index (ARI)
- Patch-level feature visualization

## 5. Experimental Results

### 5.1 Patch-Level Feature Visualization

DINOv2 patch tokens were extracted from six urban
intersection images to investigate local visual
representations.

Each image was divided into a grid of 48 × 27 patches,
producing 1,296 feature vectors per image.

A shared PCA projection was applied to visualize
patch-level features across all six images.


<img width="1500" height="2502" alt="patch_comparison" src="https://github.com/user-attachments/assets/d882ef1e-ac6e-4a35-8ca7-ecd3325a747f" />


*Figure 1. Original traffic scenes and their corresponding
DINOv2 patch-level PCA visualizations.*

| Metric | Result |
|---|---:|
| Images | 6 |
| Input resolution | 672 × 378 |
| Patch size | 14 × 14 |
| Patches per image | 1,296 |
| Total patches | 7,776 |
| Feature dimension | 384 |
| PCA explained variance (3 components) | 30.61% |

Stripe-like feature patterns were observed near pedestrian
crossings. Similar spatial color gradients were also
observed across images, suggesting potential sensitivity
to image position and scene composition.

The visualizations are exploratory and do not represent
validated semantic segmentation results.

### 5.2 Image-Level Scene Clustering

An initial experiment was conducted using 18 images
sampled from six video sequences.

DINOv2 embeddings were extracted and analyzed using
PCA, K-means, and Gaussian Mixture Models.

<img width="2160" height="900" alt="clustering" src="https://github.com/user-attachments/assets/3d336446-2a39-4946-9479-89cfd96a50bf" />


*Figure 2. PCA visualization of DINOv2 image embeddings
with K-means and GMM cluster assignments.*

<img width="1980" height="864" alt="cluster_stability" src="https://github.com/user-attachments/assets/b1273f8d-b4fd-4e6b-b381-11328f7866be" />


*Figure 3. Representative images from K-means clusters.*

| Method | Silhouette Score |
|---|---:|
| K-means | 0.3618 |
| GMM | 0.3571 |

The observed clusters exhibited visual similarities
related to sidewalks, pedestrian crossings, and
intersection surroundings.

### 5.3 Clustering Stability Analysis

The experiment was extended to 120 images, with
20 frames sampled from each of six video sequences.

Clustering stability was evaluated across 20 repeated
subsampling trials, using 80% of the images from
each video per trial.


<img width="1980" height="864" alt="cluster_stability" src="https://github.com/user-attachments/assets/82b0a45c-2bb6-4922-8598-80225710bba3" />
<img width="1950" height="1170" alt="kmeans_gallery" src="https://github.com/user-attachments/assets/5b9d47e2-fdbf-4ac2-ba09-376924097b85" />


*Figure 4. Clustering separation and stability across
different numbers of clusters.*

| K | K-means ARI | GMM ARI |
|---|---:|---:|
| 2 | 0.690 | 0.556 |
| 3 | 0.590 | 0.346 |
| 4 | 0.780 | 0.350 |
| 5 | 0.810 | 0.520 |
| 6 | 0.736 | 0.457 |

K-means with five clusters achieved the highest
observed mean pairwise ARI among the tested configurations.

<img width="1950" height="1170" alt="kmeans_gallery" src="https://github.com/user-attachments/assets/d89d2689-1977-4350-8999-2fdea0eac520" />


*Figure 5. Representative images from five K-means
clusters using 120 traffic scene images.*

## 6. Limitations

- Images were collected from a single intersection.
- Temporal correlation may influence clustering results.
- Camera viewpoints and background appearance may
  influence feature similarity.
- PCA visualizations retain only part of the original
  feature variance.
- Semantic correspondence has not been independently
  validated.

## 7. Project Roadmap

- [x] V0.1 — Image-level feature extraction and clustering
- [x] V0.2 — Clustering stability analysis
- [x] V0.3 — Patch-level feature visualization
- [ ] V0.4 — Cross-view feature matching
- [ ] V1.0 — Integration with 3D reconstruction

## 8. Related Project

[Urban Intersection 3D Reconstruction](https://github.com/StephanieYOU125/urban-intersection-3d-reconstruction)

The two projects share intersection imagery and support
future investigation of 2D–3D feature association and
semantic mapping.

## 9. Technologies

- Python
- PyTorch
- DINOv2
- NumPy
- Scikit-learn
- Matplotlib
- Pillow

## 10. References

Oquab et al. (2023).
DINOv2: Learning Robust Visual Features without Supervision.

[Paper](https://arxiv.org/abs/2304.07193)

[Official DINOv2 Repository](https://github.com/facebookresearch/dinov2)
