import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os
import pandas as pd
import numpy as np
import matplotlib.patches as mpatches

plt.rcParams.update({'font.size': 46})

# Datasets and algorithms
datasets = ['hartmann4', 'levy5', 'hartmann6','rosenbrock6', 'stybtang7', 'pd1_lm1b', 'pd1_cifar', 'pd1_wmt']
# algorithms = [
#     'EI', 'DynMeanBO-EI', 'PiBO',
#     'LogNEI', 'DynMeanBO-LogEI', 'MCpi-LogEI',
#     'MES', 'DynMeanBO-MES', 'MCpi-MES',
# ]

algorithms = [
    'DynMeanBO-EI', 'PiBO',
    'DynMeanBO-LogEI', 'MCpi-LogEI',
    'DynMeanBO-MES', 'MCpi-MES',
]
kernels = ['RBF']

# Color mapping for core algorithms
core_color_map = {
    'EI': 'tab:blue',
    'LogEI': 'tab:orange',
    'KG': 'tab:green',
    'MES': 'tab:red',
    'PI': 'tab:purple',
    'TS': 'tab:brown',
    'UCB': 'tab:pink',
    'LogNEI': 'tab:cyan',
    'PiBO': 'tab:olive',
    'Sampling': 'tab:gray',
    'MCpi-LogEI': '#8c564b',  
    'MCpi-MES': '#17becf'    
}

benchmark_init = {
    'hartmann4':5, 
    'levy5':6, 
    'hartmann6':7,
    'rosenbrock6':7, 
    'stybtang7':8, 
    'pd1_lm1b':5, 
    'pd1_cifar':5, 
    'pd1_wmt':5,
    'levy20':8, 
    'rosenbrock20':8,
    'ackley20':8,
}

# Get the core algorithm name for consistent coloring
def get_core_algo(algo):
    if algo.startswith("DynMeanBO-"):
        return algo[len("DynMeanBO-"):]
    if algo == 'LogNEI':
        return 'LogEI'
    return algo

def get_algo_color(algorithm):
    """Get consistent color for each algorithm based on core algorithm."""
    core_algo = get_core_algo(algorithm)
    return core_color_map.get(core_algo, 'tab:gray')

# Read all results
all_datas = {}
for dataset in datasets:
    for algorithm in algorithms:
        for kernel in kernels:
            csv_files = glob.glob(f"results_bad/test/{dataset}/{algorithm}/{kernel}/*.csv")
            if not csv_files:
                print(f"No file found: {dataset}, {algorithm}, {kernel}")
                continue
            # Read all CSVs
            dfs = [pd.read_csv(f) for f in csv_files]
            # Find the minimum number of rows
            min_len = min(df.shape[0] for df in dfs)

            # Trim all dfs to the same length
            dfs_trimmed = [df.iloc[:min_len, :].copy() for df in dfs]

            # Merge columns
            df_merged = dfs_trimmed[0].iloc[:, [0]].copy()  # first column = iteration
            for i, df in enumerate(dfs_trimmed):
                if algorithm == 'Sampling':
                    df_merged[f"run_{i}"] = df.iloc[:, -2]  # y value
                else:
                    df_merged[f"run_{i}"] = df.iloc[:, -3]  # y value
            all_datas[f"{dataset}_{algorithm}_{kernel}"] = df_merged

output_dir = "plots_result/time/experiment2/bad"
os.makedirs(output_dir, exist_ok=True)

records_mean_time = []

# Draw violin plots
for dataset in datasets:
    for kernel in kernels:
        labels = []
        times_each_iter = []
        colors = []

        for algorithm in algorithms:
            key = f"{dataset}_{algorithm}_{kernel}"
            if key not in all_datas:
                continue
            df = all_datas[key]

            bo_iterations = min_len - benchmark_init.get(dataset)
            print(f'{dataset}-{algorithm}: bo_iterations:{bo_iterations}')

            # Calculate total BO time and average per iteration
            total_time_bo = df.iloc[-1, 1:] - df.iloc[benchmark_init.get(dataset) + 1, 1:]
            print('total_time_bo:', total_time_bo)

            # Calculate average time per BO iteration across runs
            time_per_run = total_time_bo / bo_iterations

            mean_value = np.mean(time_per_run.values)  # record mean time
            records_mean_time.append({
                "dataset": dataset,
                "algorithm": algorithm,
                "mean_time": mean_value
            })

            time_per_run_log = np.log10(time_per_run.values)
            # time_per_run_log = time_per_run.values
            times_each_iter.append(time_per_run_log)
            label = 'LogEI' if algorithm == 'LogNEI' else algorithm
            labels.append(label)
            colors.append(get_algo_color(algorithm))

        # If no data found for this dataset, skip
        if not times_each_iter:
            continue

        plt.figure(figsize=(14, 7))

        # Draw violin plot
        parts = plt.violinplot(
            dataset=times_each_iter,
            positions=np.arange(len(labels)),
            showmeans=True,  # Show mean as a white dot
            showmedians=False,
            showextrema=True
        )

        # Set colors and hatch
        for pc, color, label in zip(parts['bodies'], colors, labels):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
            pc.set_edgecolor('black')
            pc.set_linewidth(0.5)
            if label.startswith("DynMeanBO-"):
                pc.set_hatch('//')  #  DynMeanBO

        # Hide x-axis labels
        plt.xticks([])

        # === ===
        for i in range(2, len(labels), 2): 
            plt.axvline(x=i - 0.5, color='k', linestyle=(0, (5, 5)), linewidth=1, alpha=0.3)

         #-----------------------------x faster-----------------
        #-----------------------------------------------------

        pair_list = [
            ("DynMeanBO-EI", "PiBO"),
            ("DynMeanBO-LogEI", "MCpi-LogEI"),
            ("DynMeanBO-MES", "MCpi-MES"),
        ]

        label_to_pos = {label: i for i, label in enumerate(labels)}

        ymin, ymax = plt.ylim()
        offset = 0.05 * (ymax - ymin) 

        for i, (dyn_algo, base_algo) in enumerate(pair_list):

            if dyn_algo not in labels or base_algo not in labels:
                continue

            dyn_mean = next(
                d["mean_time"] for d in records_mean_time
                if d["dataset"] == dataset and d["algorithm"] == dyn_algo
            )
            base_mean = next(
                d["mean_time"] for d in records_mean_time
                if d["dataset"] == dataset and d["algorithm"] == base_algo
            )

            # 
            dyn_time = dyn_mean
            base_time = base_mean
            speedup = base_time / dyn_time
            print('----------speedup:', speedup)

            xpos = (label_to_pos[dyn_algo] + label_to_pos[base_algo]) / 2
            y_dyn = np.median(times_each_iter[label_to_pos[dyn_algo]])
            y_base = np.median(times_each_iter[label_to_pos[base_algo]])
            ypos = (y_dyn + y_base) / 2

            plt.text(
                xpos,
                ypos,
                f"x{speedup:.2f} ",
                ha="center",
                va="bottom",
                fontsize=24,
                fontweight="bold",
                color="black"
            )
        #-----------------------------------------------------
        #-----------------------------------------------------


        if dataset == 'hartmann4' or dataset=='levy20':
            plt.ylabel("log$_{10}$(Time [s])")

        plt.title(f"{dataset}",fontsize=58)
        plt.tight_layout()

        # Save plot
        save_path = os.path.join(output_dir, f"{dataset}_{kernel}_per_iteration_time_violin.pdf")
        plt.savefig(save_path)
        plt.close()


##-------------------save mean value-------------------
df_records = pd.DataFrame(records_mean_time)
df_records.to_excel(os.path.join(output_dir, "algorithm_time_per_iter_mean.xlsx"),
                    index=False)
print("Saved mean time results to Excel.")

# -------- Generate a separate legend --------
# -------- Generate a separate legend --------
legend_handles = []
seen = set()
for algo in algorithms:
    label = 'LogEI' if algo == 'LogNEI' else algo
    if label in seen:
        continue
    color = get_algo_color(algo)
    if algo.startswith("DynMeanBO-"):
        patch = mpatches.Patch(facecolor=color, hatch='//', edgecolor='black', label=label)
    else:
        patch = mpatches.Patch(facecolor=color, edgecolor='black', label=label)
    legend_handles.append(patch)
    seen.add(label)

# ==== 
dpi = 100
n_items = len(legend_handles)
ncol = (n_items) // 1  

fig_temp = plt.figure(dpi=dpi)
legend = fig_temp.legend(legend_handles, [h.get_label() for h in legend_handles],
                         loc='center', ncol=ncol, fontsize=14, frameon=False)
fig_temp.canvas.draw()
bbox = legend.get_tightbbox(fig_temp.canvas.get_renderer())
width = (bbox.x1 - bbox.x0) / dpi
height = (bbox.y1 - bbox.y0) / dpi
plt.close(fig_temp)

# ==== 
fig_final = plt.figure(figsize=(width, height), dpi=dpi, facecolor='none')
plt.legend(legend_handles, [h.get_label() for h in legend_handles],
           loc='center', ncol=ncol, fontsize=14, frameon=False)
plt.axis('off')

plt.savefig(os.path.join(output_dir, "legend.pdf"),
            format='pdf', bbox_inches='tight', pad_inches=0, transparent=True)
plt.close()

