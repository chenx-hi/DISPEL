#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:-../datasets}"

run_setting() {
    local downstream_dataset="$1"
    local task_type="$2"
    local metric="$3"
    local tokenizer_tune_epochs="$4"
    local single_graph_csv="$5"
    local multi_graph_csv="$6"

    local -a single_graphs
    local -a multi_graphs
    IFS=',' read -r -a single_graphs <<< "${single_graph_csv}"
    IFS=',' read -r -a multi_graphs <<< "${multi_graph_csv}"

    echo "========== ${downstream_dataset}: pretrain once =========="
    "${PYTHON_BIN}" main.py \
        --run_type pretrain \
        --root "${DATA_ROOT}" \
        --pretrain_single_graph_data "${single_graphs[@]}" \
        --pretrain_multi_graph_data "${multi_graphs[@]}"

    for shot in {1..10}; do
        echo "========== ${downstream_dataset}: ${shot}-shot =========="
        "${PYTHON_BIN}" main.py \
            --run_type adapt \
            --root "${DATA_ROOT}" \
            --pretrain_single_graph_data "${single_graphs[@]}" \
            --pretrain_multi_graph_data "${multi_graphs[@]}" \
            --data_name "${downstream_dataset}" \
            --task_type "${task_type}" \
            --metric "${metric}" \
            --k_shot "${shot}" \
            --tokenizer_tune_epochs "${tokenizer_tune_epochs}"
    done
}

# Leave one dataset out: pretrain on the other four, then reuse that checkpoint
# for all ten downstream shot settings.
run_setting "PubMed"     "node_cls"  "acc" "10"  "Reddit,FB15k_237"         "HIV,PROTEINS"
run_setting "Reddit"     "node_cls"  "acc" "10" "PubMed,FB15k_237"         "HIV,PROTEINS"
run_setting "PROTEINS"   "graph_cls" "auc" "10" "PubMed,Reddit,FB15k_237"  "HIV"
run_setting "HIV"        "graph_cls" "auc" "10" "PubMed,Reddit,FB15k_237"  "PROTEINS"
run_setting "FB15k_237"  "link_cls"  "acc" "10" "PubMed,Reddit"            "HIV,PROTEINS"
