"""
Create a synthetic test dataset for RiGPS testing
"""
import numpy as np
import pandas as pd
import os

def create_synthetic_dataset(n_cells=500, n_genes=1000, n_clusters=3, seed=42):
    """
    Create a synthetic single-cell RNA-seq dataset

    Parameters:
    - n_cells: number of cells
    - n_genes: number of genes
    - n_clusters: number of cell types
    - seed: random seed for reproducibility
    """
    np.random.seed(seed)

    # Generate cluster assignments
    cluster_labels = np.random.randint(0, n_clusters, size=n_cells)

    # Generate gene expression data with more variance
    X = np.zeros((n_cells, n_genes))

    for cluster_id in range(n_clusters):
        cluster_mask = cluster_labels == cluster_id
        n_cluster_cells = np.sum(cluster_mask)

        # Each cluster has different mean expression for different genes
        base_expression = np.random.exponential(2.0, n_genes) + 0.5
        cluster_specific = np.random.exponential(3.0, n_genes) * (cluster_id + 1)

        # Add noise with log-normal distribution (more realistic for RNA-seq)
        for i in range(n_cluster_cells):
            noise = np.random.lognormal(0, 0.5, n_genes)
            X[cluster_mask][i] = (base_expression + cluster_specific) * noise

    # Add some very low expression genes (realistic for RNA-seq)
    X = X + np.random.exponential(0.1, X.shape)

    # Ensure diversity in gene expression levels
    X = X * np.random.uniform(0.5, 2.0, n_genes)

    # Create DataFrame
    gene_names = [f"Gene_{i}" for i in range(n_genes)]
    df = pd.DataFrame(X, columns=gene_names)

    # Add cluster labels as last column
    df['cell_type'] = cluster_labels

    return df

if __name__ == "__main__":
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)

    # Create synthetic dataset
    print("Creating synthetic test dataset...")
    df = create_synthetic_dataset(n_cells=500, n_genes=1000, n_clusters=3)

    # Save as HDF5 format
    output_path = 'data/Chu1.hdf'
    df.to_hdf(output_path, key='data', mode='w')
    print(f"Dataset saved to {output_path}")
    print(f"Shape: {df.shape[0]} cells x {df.shape[1]-1} genes")
    print(f"Number of clusters: {len(df['cell_type'].unique())}")
    print(f"Cluster distribution: {df['cell_type'].value_counts().to_dict()}")
