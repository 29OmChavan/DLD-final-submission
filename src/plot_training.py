import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path

def plot_training_curves():
    """Generate training curves from experiment history files."""
    
    # Set up the plot
    plt.style.use('default')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Colors for different methods
    colors = {'baseline': '#1f77b4', 'jitter': '#ff7f0e', 'smooth': '#2ca02c'}
    
    # Plot data for each experiment
    experiments = [
        ('baseline', 'Baseline'),
        ('jitter', 'Color Jitter'),
        ('smooth', 'Label Smoothing')
    ]
    
    for exp_name, label in experiments:
        history_file = f'experiments/{exp_name}/history.csv'
        
        if os.path.exists(history_file):
            df = pd.read_csv(history_file)
            
            # Plot validation accuracy
            ax1.plot(df['epoch'], df['val_acc'], 
                    label=label, color=colors[exp_name], linewidth=2)
            
            # Plot validation ECE
            ax2.plot(df['epoch'], df['val_ece'], 
                    label=label, color=colors[exp_name], linewidth=2)
        else:
            print(f"Warning: {history_file} not found")
    
    # Customize plots
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Validation Accuracy (%)')
    ax1.set_title('Validation Accuracy Over Training')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(60, 80)  # Adjust based on your data range
    
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Validation ECE (%)')
    ax2.set_title('Validation ECE Over Training')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(10, 20)  # Adjust based on your data range
    
    plt.tight_layout()
    
    # Save the plot
    os.makedirs('figures', exist_ok=True)
    plt.savefig('figures/training_curves.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('figures/training_curves.png', dpi=300, bbox_inches='tight')
    
    print("Training curves saved to:")
    print("- figures/training_curves.pdf")
    print("- figures/training_curves.png")
    
    plt.show()

def create_results_summary():
    """Create a summary table of final results."""
    
    results = []
    experiments = ['baseline', 'jitter', 'smooth']
    
    for exp_name in experiments:
        results_file = f'experiments/{exp_name}/results.csv'
        if os.path.exists(results_file):
            df = pd.read_csv(results_file)
            results.append({
                'Method': exp_name.replace('baseline', 'Baseline')
                              .replace('jitter', 'Color Jitter')
                              .replace('smooth', 'Label Smoothing'),
                'Test Accuracy (%)': f"{df['test_acc'].iloc[0]:.2f}",
                'Test ECE (%)': f"{df['test_ece'].iloc[0]:.2f}",
                'Val Accuracy (%)': f"{df['val_acc'].iloc[0]:.2f}"
            })
    
    if results:
        summary_df = pd.DataFrame(results)
        print("\nResults Summary:")
        print(summary_df.to_string(index=False))
        
        # Save to CSV
        summary_df.to_csv('figures/results_summary.csv', index=False)
        print(f"\nSummary saved to: figures/results_summary.csv")

if __name__ == "__main__":
    print("Generating training curves and results summary...")
    plot_training_curves()
    create_results_summary()


