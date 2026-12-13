#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np
import math


def ransac_with_bspline(x, y, threshold=0.01, max_iters=1000, ransac_seed=42, k=3, sampled_x_intervals=None, sampled_y_intervals=None):
    """
    RANSAC + B-spline fitting.
    Randomly samples B-spline models and selects the one with most inliers.
    
    Parameters:
    - x, y: data points (1D arrays)
    - threshold: inlier threshold (residual)
    - max_iters: max RANSAC iterations
    - ransac_seed: random seed
    - k: spline degree
    
    Returns:
    - best_spline: fitted B-spline
    - best_inliers: boolean mask of inliers used by best model
    """
    from scipy.interpolate import UnivariateSpline
    
    np.random.seed(ransac_seed)
    best_inliers = None
    best_spline = None
    best_inlier_count = 0
    best_chosen_x = None
    best_chosen_y = None

    for iteration in range(max_iters):
        # For each interval, randomly pick one index if available
        chosen_x = []
        chosen_y = []
        for xi_arr, yi_arr in zip(sampled_x_intervals, sampled_y_intervals):
            if len(xi_arr) > 0:
                idx = np.random.randint(0, len(xi_arr))
                chosen_x.append(xi_arr[idx])
                chosen_y.append(yi_arr[idx])
        x_sample = np.array(chosen_x)
        y_sample = np.array(chosen_y)
        
        # Sort by x
        sort_idx = np.argsort(x_sample)
        x_sample = x_sample[sort_idx]
        y_sample = y_sample[sort_idx]
        
        try:
            # Fit spline on sample (require at least k+1 points)
            spline = UnivariateSpline(x_sample, y_sample, k=k, s=0.01)
            
            # Evaluate residuals on all data
            y_pred = spline(x)
            residuals = np.abs(y - y_pred)
            inliers = residuals < threshold
            inlier_count = np.sum(inliers)
            
            if inlier_count > best_inlier_count:
                best_inlier_count = inlier_count
                best_inliers = inliers
                best_chosen_x = x_sample.copy()
                best_chosen_y = y_sample.copy()                
                best_spline = spline
        except:
            continue
    
    if best_spline is None:
        raise ValueError('RANSAC failed: no valid spline found')

    return best_spline, best_inliers, best_chosen_x, best_chosen_y


def stratified_sample(x, y, interval_size=0.2, random_seed=42):
    """
    Stratified sampling: divide x range into intervals of size interval_size,
    select all points from each interval.
    
    Parameters:
    - x, y: input data
    - interval_size: interval width
    - random_seed: random seed
    
        Returns:
        - x_sampled_2d, y_sampled_2d: 2D sampled data (each row is one interval,
            padded with NaN to the same length)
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

    # Return a list of arrays (one list element per interval). Lengths may differ.
    return sampled_x_intervals, sampled_y_intervals


def main():
    try:
        import pandas as pd
        import matplotlib.pyplot as plt
    except Exception as e:
        print('Missing dependency:', e)
        print('Install with: pip3 install pandas matplotlib numpy scipy')
        sys.exit(1)

    # 参数设置（可直接修改）
    csv_path_str = str(Path(__file__).parent / 'TD15_processed.csv')
    threshold = 0.005          # RANSAC 内点阈值
    # RANSAC 迭代次数按经典公式计算：N = log(1 - p) / log(1 - w^s)
    desired_prob = 0.99      # 希望至少得到一次无外点样本的概率 p
    est_inlier_ratio = 0.9   # 估计的内点比例 w（根据经验调整）
    max_ransac_iters_cap = 5000
    k = 3                    # B 样条阶数
    interval = 0.01           # 分层采样区间大小（不使用时可忽略）
    ransac_seed = 42         # 随机种子

    csv_path = Path(csv_path_str)
    if not csv_path.exists():
        print('CSV not found:', csv_path)
        sys.exit(1)

    df = pd.read_csv(csv_path, header=0)

    # Use first column as x and second as y
    x = df.iloc[:, 0].values
    y = df.iloc[:, 1].values
    
    # Remove NaN values
    mask = ~(np.isnan(x) | np.isnan(y))
    x = x[mask]
    y = y[mask]

    x_min = np.min(x)
    x_max = np.max(x)
    x_range = x_max - x_min
    num_intervals = int(np.ceil(x_range / interval))
    s = num_intervals
    denom = 1.0 - (est_inlier_ratio ** s)
    n_iters = math.log(1.0 - desired_prob) / math.log(denom)
    ransac_iters = int(math.ceil(n_iters))
    ransac_iters = min(ransac_iters, max_ransac_iters_cap)
    print(n_iters, 'RANSAC iterations calculated based on parameters')

    # Stratified sampling (returns list of arrays per interval)
    sampled_x_intervals, sampled_y_intervals = stratified_sample(x, y, interval_size=interval, random_seed=ransac_seed)

    # Fit with RANSAC + B-spline
    try:
        spline, inliers, chosen_x, chosen_y = ransac_with_bspline(
            x, y,
            threshold=threshold,
            max_iters=ransac_iters,
            ransac_seed=ransac_seed,
            k=k,
            sampled_x_intervals=sampled_x_intervals,
            sampled_y_intervals=sampled_y_intervals,
        )
    except Exception as e:
        print(f'Fitting failed: {e}')
        sys.exit(1)

    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(x, y, '-', linewidth=0.8, alpha=0.3, label='raw data')
    plt.scatter(x, y, s=3, alpha=0.2)
    
    # Plot inliers from RANSAC
    inlier_x = x[inliers]
    inlier_y = y[inliers]
    plt.scatter(inlier_x, inlier_y, s=12, alpha=0.7, color='green', label='RANSAC inliers')

    # Plot sampled points from best RANSAC iteration
    plt.scatter(chosen_x, chosen_y, s=15, alpha=0.8, color='orange', marker='X', label='best sampled points')
    
    # Plot fitted spline
    xs = np.linspace(np.min(x), np.max(x), 1000)
    ys = spline(xs)
    plt.plot(xs, ys, color='red', linestyle='-', linewidth=3, zorder=20, label='RANSAC+B-spline fit')
    
    plt.xlabel(df.columns[0])
    plt.ylabel(df.columns[1])
    plt.title(f'{csv_path.name} — RANSAC + B-spline fit')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)    
    plt.show()



if __name__ == '__main__':
    main()
