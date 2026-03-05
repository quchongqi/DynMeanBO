import matplotlib.pyplot as plt
import glob
import os
import pandas as pd
import numpy as np

plt.rcParams.update({'font.size': 24})

datasets = ['hartmann4', 'levy5', 'hartmann6', 'rosenbrock6', 'stybtang7', 'pd1_lm1b', 'pd1_cifar', 'pd1_wmt']

algorithms = [
    'EI', 'DynMeanBO-EI',
    'LogNEI', 'DynMeanBO-LogEI',
    'MES', 'DynMeanBO-MES',
    'MCpi-LogEI', 'MCpi-MES',
    'PiBO','Sampling', 
]

kernels = ['RBF']

# Color mapping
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


# Line mapping
solid_algos = [
    'DynMeanBO-EI','DynMeanBO-LogEI', 'DynMeanBO-KG', 'DynMeanBO-MES', 'DynMeanBO-PI', 'DynMeanBO-TS', 'DynMeanBO-UCB',
    'MCpi-LogEI', 'MCpi-MES', 'PiBO', 
]
dashed_algos = ['EI', 'KG', 'LogNEI', 'MES', 'PI', 'TS', 'UCB', 'Sampling']
marker_algos = [ 'PiBO', 'MCpi-LogEI', 'MCpi-MES', 'Sampling']

linestyle_map = {algo: '-' for algo in solid_algos}
linestyle_map.update({algo: '--' for algo in dashed_algos})

marker_map = {
    'PiBO': 'o', 
    'MCpi-LogEI':'s', 
    'MCpi-MES':'^', 
    'Sampling': '*', 
}

Box_range_x = {
    'levy5': [6, 20], 
    'rosenbrock6': [7, 20],
    'stybtang7': [8, 25],
    'pd1_lm1b': [5, 10],
    'pd1_wmt': [5, 10],
}

Box_range_y = {
    'levy5': [0.2, 15], 
    'rosenbrock6': [0, 3000],
    'stybtang7': [-220, -120],
    'pd1_lm1b': [0.63, 0.68], 
    'pd1_wmt': [0.36, 0.52],
} 

Box_dataset = [ 
    'levy5', 
    'rosenbrock6', 
    'stybtang7',
    'pd1_lm1b', 
    'pd1_wmt',
]

Markevery_dataset = {
'hartmann4': 4,
'levy5': 5, 
'hartmann6': 6,
'rosenbrock6': 6, 
'stybtang7': 7,
'pd1_lm1b': 2,
'pd1_cifar': 2, 
'pd1_wmt': 2,
}

# Get the core algorithm name
def get_core_algo(algo):
    if algo.startswith("DynMeanBO-"):
        return algo[len("DynMeanBO-"):]
    if algo == 'LogNEI':
        return 'LogEI'
    return algo

# reading the files
all_datas = {}
for dataset in datasets:
    for algorithm in algorithms:
        for kernel in kernels:
            if algorithm == 'Sampling':
                csv_files = glob.glob(f"results/test/{dataset}/{algorithm}/{kernel}/*.csv")
            else:
                csv_files = glob.glob(f"results_bad/test/{dataset}/{algorithm}/{kernel}/*.csv")
            if not csv_files:
                print(f"There is not file: {dataset}, {algorithm}, {kernel}")
                continue
            # read all CSVs and merge
            dfs = [pd.read_csv(f) for f in csv_files]
            # Concatenate by columns, the first column is the number of iterations, and the other columns are the results of different runs
            df_merged = dfs[0].iloc[:, [0]].copy()
            for i, df in enumerate(dfs):
                if algorithm == 'Sampling':
                    df_merged[f"run_{i}"] = df.iloc[:, -1]  # Assume the second to last column is the y value
                else:
                     df_merged[f"run_{i}"] = df.iloc[:, -2]  # Assume the second to last column is the y value
            all_datas[f"{dataset}_{algorithm}_{kernel}"] = df_merged

output_dir = "plots_result/experiment2/bad"
os.makedirs(output_dir, exist_ok=True)

# plotting
for dataset in datasets:
    for kernel in kernels:
        plt.figure(figsize=(8, 6))

        for algorithm in algorithms:
            key = f"{dataset}_{algorithm}_{kernel}"
            if key not in all_datas:
                continue

            df = all_datas[key]
            if 'pd1' in dataset:
                x = df.iloc[:40, 0]
                y_all = df.iloc[:40, 1:].values.T  # shape: [num_runs, num_steps]
                best_so_far = 1 - np.maximum.accumulate(y_all, axis=1)
            else:
                x = df.iloc[:, 0]
                y_all = df.iloc[:, 1:].values.T  # shape: [num_runs, num_steps]
                best_so_far = np.minimum.accumulate(y_all, axis=1)

            # caculate mean and std
            mean_curve = best_so_far.mean(axis=0)
            std_curve = best_so_far.std(axis=0)

            color = core_color_map.get(get_core_algo(algorithm), 'black')
            ls = linestyle_map.get(algorithm, '-')
            if algorithm in marker_algos:
                marker = marker_map.get(algorithm)
                markevery = Markevery_dataset[dataset]
                # plot mean
                plt.plot(x, mean_curve, label=algorithm, color=color, linestyle=ls, linewidth=2, marker=marker, markevery=markevery)

            else:
                # plot mean
                plt.plot(x, mean_curve, label=algorithm, color=color, linestyle=ls, linewidth=2,)

            # plot region of std
            plt.fill_between(
                x,
                mean_curve - 1 * std_curve,
                mean_curve + 1 * std_curve,
                color=color,
                alpha=0.15
            )

        # tiltle and label
        plt.title(f"{dataset}", fontsize=30)
        if dataset == 'hartmann4':
            plt.xlabel("Iteration", fontsize=28)
            plt.ylabel(" Best-so-far value", fontsize=28)
        # plt.legend(fontsize=8)
        plt.tight_layout()
        plt.grid()

        #----------------------------------------------------------------
        #----------------------------------------------------------------

        if dataset in Box_dataset:

            from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

            ax = plt.gca()
            if dataset == 'stybtang7':
                zoom_ax = inset_axes(ax, width="35%", height="55%", loc="upper right")  # 
            else:
                zoom_ax = inset_axes(ax, width="35%", height="65%", loc="upper right")  # 
            # 
            for line in ax.lines:
                zoom_ax.plot(line.get_xdata(), line.get_ydata(),
                            color=line.get_color(),
                            linestyle=line.get_linestyle(),
                            linewidth=line.get_linewidth(),
                            marker=line.get_marker(),
                            markevery=line.get_markevery())
            
            x_min, x_max = Box_range_x[dataset]
            # y_min, y_max = zoom_ax.get_ylim()  # 
            y_min, y_max =Box_range_y[dataset]
            zoom_ax.set_xlim(x_min, x_max)
            zoom_ax.set_ylim(y_min, y_max)

            # 
            zoom_ax.set_xticks(Box_range_x[dataset])
            zoom_ax.set_yticks(Box_range_y[dataset])
            zoom_ax.tick_params(axis='x', labelsize=18)
            zoom_ax.tick_params(axis='y', labelsize=18)
            # zoom_ax.set_title("zoom", fontsize=10)

            # 
            # mark_inset(ax, zoom_ax, loc1=2, loc2=4, fc="none", ec="0.5")
            mark_inset(ax, zoom_ax, loc1=2, loc2=4, fc="none", ec="black")
        #----------------------------------------------------------------
        #----------------------------------------------------------------

        # save PDF
        save_path_simple = os.path.join(output_dir, f"{dataset}_{kernel}_minimum.pdf")
        plt.savefig(save_path_simple)
        plt.close()

print("Plotting is over! The result is saved in:", output_dir)


