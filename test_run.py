"""
Test script to run RiGPS with reduced parameters for verification
"""
import warnings
warnings.filterwarnings("ignore")

from RIGPS import RIGPS
from utils.preprocess import load

# Reduced parameters for faster testing
test_params = {
    "LEARN_STEPS": 10,          # Reduced from 50
    "EXPLORE_STEPS": 10,         # Reduced from 50
    "LEARN_EPSILON": 0.999,
    "EXPLORE_EPSILON": 0.6,
    "N_STATES": 32,              # Reduced from 64
    "N_ACTIONS": 2,
    "TARGET_REPLACE_ITER": 50,   # Reduced from 100
    "MEMORY_CAPACITY": 400,      # Reduced from 800
    "seed": 1,
    "filter_model": ["KBest"],   # Only use one model for faster testing
    "prior_model": ["KBest"],    # Only use one model
    "INJECTION_NUMBER": 100,     # Reduced from 800
    "filter": True,
}

if __name__ == "__main__":
    print("=" * 60)
    print("RiGPS - Baseline Test Run")
    print("=" * 60)

    dataset = 'Chu1'
    print(f"\nDataset: {dataset}")

    try:
        # Load data
        print("\n[1/3] Loading data...")
        X, y = load(dataset)
        print(f"  ✓ Data loaded: {X.shape[0]} cells x {X.shape[1]} genes")
        print(f"  ✓ Number of cell types: {len(set(y.flatten()))}")

        # Initialize RiGPS
        print("\n[2/3] Initializing RiGPS...")
        rigps = RIGPS(dataset, X, y, test_params, show=True)
        print("  ✓ RiGPS initialized")

        # Run algorithm
        print("\n[3/3] Running RiGPS algorithm...")
        print("-" * 60)
        optimal_gene_set = rigps.run()
        print("-" * 60)

        # Print results
        print("\n" + "=" * 60)
        print("RESULTS SUMMARY")
        print("=" * 60)
        print(f"Optimal number of genes selected: {optimal_gene_set['n_feature_selected']}")
        print(f"NMI Score: {optimal_gene_set['NMI']:.4f}")
        print(f"ARI Score: {optimal_gene_set['ARI']:.4f}")
        print(f"SI Score: {optimal_gene_set['SI']:.4f}")
        print(f"Total time: {optimal_gene_set['time']:.2f} seconds")
        print("\n✓ Test run completed successfully!")
        print("=" * 60)

    except Exception as e:
        print(f"\n✗ Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        exit(1)
