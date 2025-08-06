import scanpy as sc
import numpy as np
from ParamRepulsor.src.parampacmap import ParamPaCMAP

np.random.seed(42)

print("Loading AnnData...")
data_path = '/usr/xtmp/UBC2025/data/human_cell_atlas.h5ad'
adata = sc.read_h5ad(data_path)
# print(f"Loaded data with shape: {adata.shape}")

# print("Saving cluster and subcluster labels...")
# cluster_labels = adata.obs['cluster_id'].to_numpy()
# subcluster_labels = adata.obs['subcluster_id'].to_numpy()
# np.save('/usr/xtmp/UBC2025/data/labels_cluster.npy', cluster_labels)
# np.save('/usr/xtmp/UBC2025/data/labels_subcluster.npy', subcluster_labels)
# print("Labels saved.")

# Handle dense or sparse matrix
X = adata.X
print(X.shape)

# # Identify and remove bad genes and cells
# bad_genes = np.any(~np.isfinite(X), axis=0)
# bad_cells = np.any(~np.isfinite(X), axis=1)
# print(f"Found {bad_genes.sum()} bad genes and {bad_cells.sum()} bad cells with NaN or inf.")

# adata = adata[~bad_cells, :]
# adata = adata[:, ~bad_genes]
# print(f"Shape after cleanup: {adata.shape}")

# # Select highly variable genes
# print("Selecting highly variable genes...")
# sc.pp.highly_variable_genes(adata, n_top_genes=1000, flavor='seurat_v3')
# adata = adata[:, adata.var['highly_variable']]
# print(f"Shape after HVG selection: {adata.shape}")

# Convert to dense if needed
# X = adata.X.toarray()

# Save compressed matrix
# print("Saving processed gene expression matrix...")
# np.savez_compressed('/usr/xtmp/UBC2025/data/Processed_Human_Cell_Atlas_condensed.npz', X)

# #Perform DR on matrix 
# R = ParamPaCMAP(n_components=2).fit_transform(X)

