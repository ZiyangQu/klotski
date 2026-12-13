#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np
import math
from scipy.interpolate import UnivariateSpline
import pandas as pd
import matplotlib.pyplot as plt


def ransac_with_bspline(x, y, threshold=0.01, max_iters=1000, ransac_seed=42, k=3, 
                        sampled_x_intervals=None, sampled_y_intervals=None):
    """
    RANSAC + B-spline fitting.
    Randomly samples B-spline models and selects the one with most inliers.
    """
    np.random.seed(ransac_seed)
    best_inliers = None
    best_spline = None
    best_inlier_count = 0

    for iteration in range(max_iters):
        chosen_x = []
        chosen_y = []
        for xi_arr, yi_arr in zip(sampled_x_intervals, sampled_y_intervals):
            if len(xi_arr) > 0:
                idx = np.random.randint(0, len(xi_arr))
                chosen_x.append(xi_arr[idx])
                chosen_y.append(yi_arr[idx])
        x_sample = np.array(chosen_x)
        y_sample = np.array(chosen_y)
        
        sort_idx = np.argsort(x_sample)
        x_sample = x_sample[sort_idx]
        y_sample = y_sample[sort_idx]
        
        try:
            spline = UnivariateSpline(x_sample, y_sample, k=k, s=0.01)
            y_pred = spline(x)
            residuals = np.abs(y - y_pred)
            inliers = residuals < threshold
            inlier_count = np.sum(inliers)
            
            if inlier_count > best_inlier_count:
                best_inlier_count = inlier_count
                best_inliers = inliers
                best_spline = spline
        except:
            continue
    
    if best_spline is None:
        raise ValueError('RANSAC failed: no valid spline found')

    return best_spline, best_inliers


def stratified_sample(x, y, interval_size=0.01, random_seed=42):
    """
    Stratified sampling: divide x range into intervals.
    """
    np.random.seed(random_seed)
    x_min = np.min(x)
    x_max = np.max(x)
    x_range = x_max - x_min
    
    sampled_x_intervals = []
    sampled_y_intervals = []
    num_intervals = int(np.ceil(x_range / interval_size))

    for i in range(num_intervals):
        start = x_min + i * interval_size
        end = start + interval_size
        mask = (x >= start) & (x < end)
        interval_indices = np.where(mask)[0]

        if len(interval_indices) > 0:
            sampled_x_intervals.append(x[interval_indices])
            sampled_y_intervals.append(y[interval_indices])

    return sampled_x_intervals, sampled_y_intervals


def process_csv(csv_path, threshold=0.005, k=3, interval=0.01, ransac_seed=42, max_iters=1000):
    """
    Process a single CSV file and return the fitted spline.
    """
    df = pd.read_csv(csv_path, header=0)
    x = df.iloc[:, 0].values
    y = df.iloc[:, 1].values
    
    # Remove NaN values
    mask = ~(np.isnan(x) | np.isnan(y))
    x = x[mask]
    y = y[mask]
    
    if len(x) == 0:
        print(f'  Warning: {csv_path.name} has no valid data')
        return None
    
    x_min = np.min(x)
    x_max = np.max(x)
    x_range = x_max - x_min
    num_intervals = int(np.ceil(x_range / interval))
    
    denom = 1.0 - (0.9 ** num_intervals)
    n_iters = math.log(1.0 - 0.99) / math.log(denom)
    ransac_iters = int(math.ceil(n_iters))
    ransac_iters = min(ransac_iters, max_iters)
    
    sampled_x_intervals, sampled_y_intervals = stratified_sample(x, y, interval_size=interval, random_seed=ransac_seed)
    
    try:
        spline, inliers = ransac_with_bspline(
            x, y,
            threshold=threshold,
            max_iters=ransac_iters,
            ransac_seed=ransac_seed,
            k=k,
            sampled_x_intervals=sampled_x_intervals,
            sampled_y_intervals=sampled_y_intervals,
        )
        return spline
    except Exception as e:
        print(f'  Fitting failed for {csv_path.name}: {e}')
        return None


def main():
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print('Missing dependency:', e)
        print('Install with: pip3 install pandas matplotlib numpy scipy')
        sys.exit(1)

    # Get all CSV files in current directory
    csv_dir = Path(__file__).parent
    csv_files = sorted(csv_dir.glob('TD*_processed.csv'))
    
    if not csv_files:
        print('No CSV files found')
        sys.exit(1)
    
    print(f'Found {len(csv_files)} CSV files')
    
    # Parameters
    threshold = 0.005
    k = 3
    interval = 0.01
    ransac_seed = 42
    max_iters = 5000
    
    # Process all CSV files
    splines = {}
    for csv_path in csv_files:
        print(f'Processing {csv_path.name}...')
        spline = process_csv(csv_path, threshold=threshold, k=k, interval=interval, 
                            ransac_seed=ransac_seed, max_iters=max_iters)
        if spline is not None:
            splines[csv_path.name] = spline
    
    if not splines:
        print('No successful fits')
        sys.exit(1)
    
    print(f'Successfully fitted {len(splines)} curves')
    
    # Evaluate all curves on linspace(0, 1, 2000)
    xs = np.linspace(0, 1, 2001)
    all_ys = []
    
    for csv_name, spline in splines.items():
        try:
            ys = spline(xs)
            # Subtract offset to start at 0
            ys_offset = ys - spline(0)
            all_ys.append(ys_offset)
        except Exception as e:
            print(f'  Error evaluating {csv_name}: {e}')
    
    if not all_ys:
        print('No valid evaluations')
        sys.exit(1)
    
    # Calculate mean curve
    all_ys = 5 * np.array(all_ys)
    mean_ys = np.nanmean(all_ys, axis=0)

    # Save averaged discrete points to CSV
    output_csv = csv_dir / 'mean_curve_points.csv'
    mean_df = pd.DataFrame({
        'x': xs,
        'mean_y': mean_ys,
    })
    mean_df.to_csv(output_csv, index=False)
    
    # Plot all curves and mean
    plt.figure(figsize=(14, 8))
    
    # Plot individual curves
    colors = plt.cm.tab20(np.linspace(0, 1, len(splines)))
    for i, (csv_name, ys) in enumerate(zip(splines.keys(), all_ys)):
        label = csv_name.replace('_processed.csv', '')
        plt.plot(xs, ys, alpha=0.5, linewidth=1.5, color=colors[i], label=label)
    
    # Plot mean curve (thicker, highlighted)
    plt.plot(xs, mean_ys, color='black', linestyle='-', linewidth=4, 
             zorder=100, label='Mean Curve')
    
    plt.xlabel('Normalized X (0-1)', fontsize=12)
    plt.ylabel('Y Offset', fontsize=12)
    plt.title(f'All VI Curves and Mean Curve (n={len(splines)})', fontsize=14)
    plt.legend(loc='best', fontsize=8, ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    print('Plot displayed successfully')


if __name__ == '__main__':
    main()
