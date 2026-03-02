import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Setup Paths
# This ensures the script finds the 'results' folder even if you run it from different locations
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

def run_task_1():
    print("--- Starting Task 1: Iris Data Exploration ---")
    
    # 2. Load Data
    try:
        df = sns.load_dataset('iris')
        print(f"✓ Dataset loaded. Shape: {df.shape}")
    except Exception as e:
        print(f"X Error loading dataset: {e}")
        return
    
    # 3. Save Summary Stats to a CSV in results
    stats_path = os.path.join(RESULTS_DIR, 'summary_statistics.csv')
    df.describe().to_csv(stats_path)
    print(f"✓ Summary stats saved to: {stats_path}")

    # 4. Visualizations
    sns.set_theme(style="whitegrid")

    # A. Pairplot (Scatter Relationships)
    print("Generating Pairplot...")
    pp = sns.pairplot(df, hue='species', palette='viridis', markers=["o", "s", "D"])
    pp.fig.suptitle("Iris Dataset Pairwise Relationships", y=1.02)
    pp.savefig(os.path.join(RESULTS_DIR, 'pairplot.png'))
    print("✓ Pairplot saved.")

    # B. Boxplot (Outlier Detection)
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, palette="Set3")
    plt.title("Iris Feature Boxplots (Outlier Detection)")
    plt.savefig(os.path.join(RESULTS_DIR, 'boxplot.png'))
    print("✓ Boxplot saved.")
    
    # C. Histograms (Distribution)
    # Dropping 'species' for the histogram as it's non-numeric
    df.select_dtypes(include=['number']).hist(bins=15, figsize=(10, 8), color='skyblue', edgecolor='black')
    plt.suptitle("Feature Value Distributions")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(RESULTS_DIR, 'histograms.png'))
    print("✓ Histograms saved.")
    
    plt.close('all') 
    print("\n--- Task 1 Successfully Completed! ---")
    print(f"All outputs are located in: {RESULTS_DIR}")

if __name__ == "__main__":
    run_task_1()