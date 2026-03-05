#!/bin/bash

SEEDS=(50 51 52 53 54 55 56 57 58 59)
ALGORITHMS=(ei kg logei mes pi pibo sampling ts ucb dynmeanbo_ei dynmeanbo_kg dynmeanbo_logei dynmeanbo_mes dynmeanbo_pi dynmeanbo_ts dynmeanbo_ucb colabo_logei colabo_mes)
BENCHMARKS=(levy5 lm1b rosenbrock6 cifar hartmann3 hartmann4 hartmann6 stybtang7 wmt)
MODELS_1=(singletask_dynmeanbo_rbf singletask_dynmeanbo_matern)
MODELS_2=(singletask_lognormal_rbf singletask_lognormal_matern)


MAX_PARALLEL=6

# Do not clear success_log.txt, keep historical success records
> error_log.txt  # Clear only the error log

# Create a temporary file to store the command to be run
TEMP_CMD_FILE=$(mktemp)

for seed in "${SEEDS[@]}"; do
  for bench in "${BENCHMARKS[@]}"; do
    for algo in "${ALGORITHMS[@]}"; do
      if [[ "$algo" == *dynmeanbo* ]]; then
        for mod in "${MODELS_1[@]}"; do
          cmd="python benchmarking/ax_run.py seed=$seed algorithm=$algo benchmark=$bench model=$mod hydra.run.dir=."
          if ! grep -Fxq "[SUCCESS] $cmd" success_log.txt; then   # Execute if not in success_log.txt
            echo "$cmd" >> "$TEMP_CMD_FILE"
          fi
        done
      else
        for mod in "${MODELS_2[@]}"; do
          cmd="python benchmarking/ax_run.py seed=$seed algorithm=$algo benchmark=$bench model=$mod hydra.run.dir=."
          if ! grep -Fxq "[SUCCESS] $cmd" success_log.txt; then   # Execute if not in success_log.txt
            echo "$cmd" >> "$TEMP_CMD_FILE"
          fi
        done
      fi
    done
  done
done

# Execute the remaining commands in parallel
cat "$TEMP_CMD_FILE" | xargs -P "$MAX_PARALLEL" -I CMD bash -c '
  echo "Running: CMD"
  if eval "CMD"; then
    echo "[SUCCESS] CMD" >> success_log.txt
  else
    echo "[FAILED] CMD" >> error_log.txt
  fi
'

# Deleting temporary files
rm "$TEMP_CMD_FILE"
