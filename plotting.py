import pandas as pd
import matplotlib.pyplot as plt
import json
import numpy as np

def run(t = 1):
    df = pd.read_csv('tugofwar_results.csv')
    if df.empty:
        print("no results")
        return

    df['devArr'] = df['devArr'].apply(json.loads)
    df['dispArr'] = df['dispArr'].apply(json.loads)
    df['velArr'] = df['velArr'].apply(json.loads)
    df['accArr'] = df['accArr'].apply(json.loads)

    devArr = np.concatenate(df['devArr'].values)
    dispArr = np.concatenate(df['dispArr'].values)
    velArr = np.concatenate(df['velArr'].values)
    accArr = np.concatenate(df['accArr'].values)

    print(f"""
Statistics:
Total games: {len(df)}
time interval considered: {t} seconds
Avg time: {df['time'].mean():.4f} (std: {df['time'].std():.4f})
Max time: {df['time'].max()} (Game No: {df['time'].idxmax() + 1})
Min time: {df['time'].min()} (Game No: {df['time'].idxmin() + 1})
Team A wins: ({(df['winner']=='A').sum()})
Team B wins: ({(df['winner']=='B').sum()})
""")
# Displacement -> mean: {np.mean(dispArr):.4f}, median: {np.median(dispArr):.4f}, min: {np.min(dispArr):.4f}, max: {np.max(dispArr):.4f} (std dev: {np.std(dispArr):.4f})
# Velocity -> mean: {np.mean(velArr):.4f}, median: {np.median(velArr):.4f}, min: {np.min(velArr):.4f}, max: {np.max(velArr):.4f} (std: {np.std(velArr):.4f})
# Acceleration -> mean: {np.mean(accArr):.4f}, median: {np.median(accArr):.4f}, min: {np.min(accArr):.4f}, max: {np.max(accArr):.4f} (std: {np.std(accArr):.4f})
# """)

    plots = [
        ('scatter deviation vs velocity', devArr, velArr, 'displacement from center', 'velocity', 'blue'),
        ('scatter acceleration vs velocity', accArr, velArr, 'acceleration', 'velocity', 'purple'),
        ('displacement histogram', dispArr, None, 'displacement', 'Frequency', 'orange'),
        ('velocity histogram', velArr, None, 'velocity', 'Frequency', 'green')
    ]

    fig, axs = plt.subplots(2, 2, figsize=(8, 6))
    axs = axs.flatten()

    for ax, (title, x, y, xlabel, ylabel, color) in zip(axs, plots):
        if y is not None:
            ax.scatter(x, y, marker='o', color=color, alpha=0.7)
        else:
            ax.hist(x, bins=30, color=color, alpha=0.7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True)

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.35, wspace=0.3)
    fig.canvas.manager.set_window_title('analysis')
    plt.show()

if __name__== '__main__':
    run()