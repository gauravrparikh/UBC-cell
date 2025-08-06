import scanpy as sc
import anndata as ad
import numpy as np


data_path='/usr/xtmp/UBC2025/data/human_cell_atlas.h5ad'
np.random.seed(42)  # For reproducibility 
adata = sc.read_h5ad(data_path)
freq_matrix = adata.X
print(adata.X.shape)
sc.pp.highly_variable_genes(adata, n_top_genes=1000) # reason about this. It does mean adjusted variance of some sort. 
adata = adata[:, adata.var['highly_variable']]
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

np.savez_compressed('/usr/xtmp/UBC2025/data/Processed_Human_Cell_Atlas_condensed.npz', freq_matrix=freq_matrix)


labels_cluster = adata.obs['cluster_id'] 
labels_subcluster = adata.obs['subcluster_id']
np.save('/usr/xtmp/UBC2025/data/labels_cluster.npy', labels_cluster.to_numpy())
np.save('/usr/xtmp/UBC2025/data/labels_subcluster.npy', labels_subcluster.to_numpy())






