#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.

# Submit a full experiment as a Slurm dependency DAG.
#
#   bash slurm_submit.sh default              # submit
#   bash slurm_submit.sh default --dry-run    # print the sbatch calls only
#   NGRAM=1 bash slurm_submit.sh default      # same preset, different n-gram
# Each job runs one run_experiment.py phase; an array job splits the phase's keys or clean cells over its tasks.
# Job "setup" runs the prompts phase. Job "phi" runs the baseline phase early, to build every key's phi corpus
# from its bank traces; job "baseline" runs it again after query to score the suspects.
# Resources: GPU jobs get 1 GPU and 8 CPUs per task; setup, merge, phi, baseline and score are CPU-only.
# Dependencies (all arrows are afterok):
# prompts -> clean -> warmup -> pool
# prompts -> wm_train; (wm_train + warmup) -> distill -> query
# prompts -> wm_bank; (wm_bank + warmup) -> bank -> merge
# wm_bank -> phi; (phi + query) -> baseline
# (merge + pool + query + baseline) -> score
# Use DD_RESUME=1 only to resume the same immutable launch.
set -uo pipefail

# Inputs: a preset name from configs/experiments.py and an optional --dry-run. Environment variables set the site
# options below and override preset values (the usage line lists the overrides).
PRESET=${1:-default}
DRY=0
case "${2:-}" in
  "")          ;;
  --dry-run)   DRY=1 ;;
  *) echo "unknown argument: $2" >&2
     echo "usage: [N_STUDENTS=n] [N_KEYS=n] [N_TRACES_PHI=n] [QUERY_N_PROMPTS=n] [QUERY_N_TEXTS=n] [BASELINE_MAX_TEXTS=n] [NULL_FOLDS=n] [ARRAY_CONCURRENCY=n] [CLEAN_MERGED=0|1] [DD_RESUME=0|1] [TIME_LIMIT=HH:MM:SS] [NGRAM=n] [DETECT=<corpus>] bash slurm_submit.sh <preset> [--dry-run]" >&2
     exit 2 ;;
esac

# Site settings. REPO is the package parent; DD_OUT_ROOT must be shared/durable.
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
OUT_ROOT=${DD_OUT_ROOT:?set DD_OUT_ROOT to an output directory}
# All phases share this directory; reject node-local storage unless explicitly allowed.
case "$OUT_ROOT" in
  /tmp/*|/var/tmp/*|/dev/shm/*|/scratch/local/*)
    if [ "${DD_ALLOW_LOCAL_OUT_ROOT:-0}" != "1" ]; then
      echo "FATAL: DD_OUT_ROOT=$OUT_ROOT is node-local. Each phase runs on a different" >&2
      echo "       node and would see an empty directory. Use shared storage, or set" >&2
      echo "       DD_ALLOW_LOCAL_OUT_ROOT=1 if this really is a single-node run." >&2
      exit 1
    fi ;;
esac
LOGD=$OUT_ROOT/logs
# Optional Slurm account, and a conda environment activated here and in every job.
ACCOUNT=${ACCOUNT:-}
CONDA_ENV=${CONDA_ENV:-}
# Comma-separated nodes to avoid, such as hosts with a stalled shared mount.
EXCLUDE=${EXCLUDE:-}
# This script and its jobs use only the local Hugging Face cache unless HF_OFFLINE=0.
HF_OFFLINE=${HF_OFFLINE:-1}
[ "$HF_OFFLINE" = "1" ] && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
NGRAM=${NGRAM:-0}
# Numeric overrides use 0 to keep the preset; N_KEYS also sets the rank-p floor.
N_STUDENTS=${N_STUDENTS:-0}
N_KEYS_OVERRIDE=${N_KEYS:-0}
N_TRACES_PHI_OVERRIDE=${N_TRACES_PHI:-0}
QUERY_N_PROMPTS_OVERRIDE=${QUERY_N_PROMPTS:-0}
QUERY_N_TEXTS_OVERRIDE=${QUERY_N_TEXTS:-0}
BASELINE_MAX_TEXTS_OVERRIDE=${BASELINE_MAX_TEXTS:-0}
NULL_FOLDS_OVERRIDE=${NULL_FOLDS:-0}
# CLEAN_MERGED=1 deletes each merged student once its gradient is dumped; it can be rebuilt from base + adapter.
CLEAN_MERGED=${CLEAN_MERGED:-0}
ARRAY_CONCURRENCY_OVERRIDE=${ARRAY_CONCURRENCY:-0}
DD_RESUME=${DD_RESUME:-0}
# Empty means in-domain; otherwise verifier-side phases use DETECT.
DETECT=${DETECT:-}
# The package is run under its folder name, so a renamed copy still works.
PKG=$(basename "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)")

mkdir -p "$LOGD"

# Artifact names omit some settings, so only an unchanged launch may reuse this root.
RUN_BASE=$OUT_ROOT/$PRESET
if [ "$DRY" -eq 0 ] && [ "$DD_RESUME" != "1" ] && [ -d "$RUN_BASE" ] \
   && [ -n "$(find "$RUN_BASE" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]; then
  echo "FATAL: $RUN_BASE is not empty. Use a fresh DD_OUT_ROOT for a new formal config." >&2
  echo "       Set DD_RESUME=1 only to resume this exact unchanged launch." >&2
  exit 1
fi

# Activate CONDA_ENV, if set, in the calling shell.
activate_env() {
  [ -z "$CONDA_ENV" ] && return 0
  eval "$(conda shell.bash hook 2>/dev/null)" && conda activate "$CONDA_ENV"
}

# Print the preset's key, student and clean-cell counts, QOS, time limit and array concurrency, after the numeric
# overrides; the counts become the array widths below.
read_cfg() {
  cd "$REPO" && python - "$PKG" "$PRESET" "$N_STUDENTS" "$N_KEYS_OVERRIDE" \
      "$N_TRACES_PHI_OVERRIDE" "$QUERY_N_PROMPTS_OVERRIDE" \
      "$QUERY_N_TEXTS_OVERRIDE" "$BASELINE_MAX_TEXTS_OVERRIDE" \
      "$NULL_FOLDS_OVERRIDE" <<'PY'
import dataclasses
import importlib
import sys

(pkg, preset, n_students, n_keys, n_phi, query_prompts, query_texts,
 baseline_max, null_folds) = sys.argv[1:]
load = importlib.import_module(f"{pkg}.configs.experiments").load
e = load(preset)
for field, raw in (("n_students", n_students), ("n_keys", n_keys),
                   ("n_traces_phi", n_phi), ("query_n_prompts", query_prompts),
                   ("query_n_texts", query_texts),
                   ("baseline_max_texts", baseline_max),
                   ("null_folds", null_folds)):
    if int(raw):
        e = dataclasses.replace(e, **{field: int(raw)})
# "-" for an unset QOS: the reader below is whitespace-split, so an empty
# field would shift time_limit into the QOS slot and concurrency into time.
print(e.n_keys, e.n_students, e.n_clean_cells, e.qos or "-", e.time_limit, e.array_concurrency)
PY
}
CFG=$(activate_env && read_cfg) || {
  echo "FATAL: could not read preset '$PRESET'"; exit 1; }
read -r N_KEYS N_STU N_CELLS QOS TLIMIT CONC <<<"$CFG"
# QOS_OVERRIDE, ARRAY_CONCURRENCY and TIME_LIMIT replace the preset's QOS, array concurrency and time limit.
QOS=${QOS_OVERRIDE:-$QOS}
[ "$QOS" = "-" ] && QOS=""
[ "$ARRAY_CONCURRENCY_OVERRIDE" -gt 0 ] && CONC=$ARRAY_CONCURRENCY_OVERRIDE

TIME_LIMIT=${TIME_LIMIT:-}
if [ -n "$TIME_LIMIT" ]; then
  TLIMIT=$TIME_LIMIT
fi

# The student, key and clean-cell arrays can run at the same time, each capped at CONC tasks: report the worst-case
# GPU count.
_min() { [ "$1" -lt "$2" ] && echo "$1" || echo "$2"; }
MAX_GPU_WAVE=$(( $(_min "$N_STU" "$CONC") + $(_min "$N_KEYS" "$CONC") + $(_min "$N_CELLS" "$CONC") ))
echo "=== $PRESET: ${N_KEYS} keys, ${N_STU} suspects, ${N_CELLS} clean cells ==="
echo "    qos=${QOS:-<none>} time=$TLIMIT concurrency=$CONC out=$OUT_ROOT/$PRESET"
echo "    concurrency is per array; independent DAG branches can request up to ${MAX_GPU_WAVE} GPUs in aggregate"
[ -n "$DETECT" ] && echo "    OOD: verifier runs on $DETECT; adversary stays on the preset dataset"
# Collect the overrides that every job receives, then validate the whole configuration once with a dry run.
cd "$REPO" && activate_env
NG_ARGS=()
[ "$NGRAM" -gt 0 ] && NG_ARGS+=(--ngram "$NGRAM")
[ "$N_STUDENTS" -gt 0 ] && NG_ARGS+=(--n-students "$N_STUDENTS")
[ "$N_KEYS_OVERRIDE" -gt 0 ] && NG_ARGS+=(--n-keys "$N_KEYS_OVERRIDE")
[ "$N_TRACES_PHI_OVERRIDE" -gt 0 ] && NG_ARGS+=(--n-traces-phi "$N_TRACES_PHI_OVERRIDE")
[ "$QUERY_N_PROMPTS_OVERRIDE" -gt 0 ] && NG_ARGS+=(--query-n-prompts "$QUERY_N_PROMPTS_OVERRIDE")
[ "$QUERY_N_TEXTS_OVERRIDE" -gt 0 ] && NG_ARGS+=(--query-n-texts "$QUERY_N_TEXTS_OVERRIDE")
[ "$BASELINE_MAX_TEXTS_OVERRIDE" -gt 0 ] && NG_ARGS+=(--baseline-max-texts "$BASELINE_MAX_TEXTS_OVERRIDE")
[ "$NULL_FOLDS_OVERRIDE" -gt 0 ] && NG_ARGS+=(--null-folds "$NULL_FOLDS_OVERRIDE")
[ "$CLEAN_MERGED" = "1" ] && NG_ARGS+=(--clean-merged)
[ -n "$DETECT" ] && NG_ARGS+=(--detect-dataset "$DETECT")
python -m $PKG.run_experiment --preset "$PRESET" --out-root "$OUT_ROOT" --dry-run \
  "${NG_ARGS[@]}" || exit 1

# Pieces of every job's command: shell-quoted paths, environment activation and offline settings.
ACTIVATE=""
printf -v Q_REPO %q "$REPO"
printf -v Q_OUT_ROOT %q "$OUT_ROOT"
printf -v Q_CONDA_ENV %q "$CONDA_ENV"
printf -v Q_HF_HOME %q "${HF_HOME:-}"
[ -n "$CONDA_ENV" ] && ACTIVATE="eval \"\$(conda shell.bash hook 2>/dev/null)\" \
&& conda activate $Q_CONDA_ENV &&"
OFFLINE=""
[ "$HF_OFFLINE" = "1" ] && OFFLINE=" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1"
# End each step before Slurm's limit so failures can be reported and flushed.
# Default: 90% of the time limit, at least 600 s; run_experiment.py kills a step's process group when it expires.
STEP_TO=$(awk -F: '{ s=0; for(i=1;i<=NF;i++) s=s*60+$i; v=int(s*9/10); print (v<600?600:v) }' <<<"$TLIMIT")
STEP_TO=${DD_STEP_TIMEOUT_S:-$STEP_TO}
JOB_SECONDS=$(awk -F: '{ s=0; for(i=1;i<=NF;i++) s=s*60+$i; print s }' <<<"$TLIMIT")
if [ "$STEP_TO" -ge "$JOB_SECONDS" ]; then
  echo "FATAL: DD_STEP_TIMEOUT_S=$STEP_TO must be below Slurm time limit $TLIMIT (${JOB_SECONDS}s)" >&2
  exit 2
fi
echo "    step timeout=${STEP_TO}s, so a wedged child dies before SLURM kills the job"

# Emit a heartbeat before environment activation so mount stalls are diagnosable.
# Thread pools are capped at 8, the CPUs each task requests.
ENV_SETUP="echo \"[task] start \$(date -Is) host=\$(hostname) job=\$SLURM_JOB_ID\${SLURM_ARRAY_TASK_ID:+ shard=\$SLURM_ARRAY_TASK_ID}\" \
&& $ACTIVATE export DD_OUT_ROOT=$Q_OUT_ROOT DD_STEP_TIMEOUT_S=$STEP_TO \
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
NUMEXPR_NUM_THREADS=8 NUMEXPR_MAX_THREADS=8 TOKENIZERS_PARALLELISM=false \
PYTORCH_ALLOC_CONF=expandable_segments:True${HF_HOME:+ HF_HOME=$Q_HF_HOME}${OFFLINE} \
&& cd $Q_REPO"

# submit <name> <array_width|0> <dependency|-> <gpus> <phase>; arrays are capped at CONC.
submit() {
  local name=$1 width=$2 dep=$3 gpus=$4 phase=$5
  local shard_arg="" array_arg="" dep_arg=""
  # Array task i runs with --shard i/width, which takes items i, i+width, ... of the phase's keys or cells.
  if [ "$width" -gt 0 ]; then
    array_arg="--array=0-$((width-1))%${CONC}"
    shard_arg="--shard \$SLURM_ARRAY_TASK_ID/$width"
  fi
  # afterok on an array job waits until every task of that array has succeeded.
  [ "$dep" != "-" ] && dep_arg="--dependency=afterok:$dep"
  # The job body: heartbeat and environment, then one run_experiment.py phase with the shared overrides.
  local module_q run_args_q
  printf -v module_q %q "$PKG.run_experiment"
  printf -v run_args_q ' %q' --preset "$PRESET" --out-root "$OUT_ROOT" \
    --phase "$phase" "${NG_ARGS[@]}"
  local body="$ENV_SETUP && python -m $module_q$run_args_q $shard_arg"
  # Resources: one node, 8 GB per CPU and the preset's time limit. --requeue lets Slurm restart the job after a
  # preemption or node failure; the phase then skips the artifacts that are already complete.
  local sb=(sbatch --parsable --job-name="dd_${PRESET}_${name}"
            --nodes=1 --mem-per-cpu=8G)
  [ -n "$QOS" ] && sb+=(--qos="$QOS")
  [ -n "$ACCOUNT" ] && sb+=(--account="$ACCOUNT")
  sb+=(
            --time="$TLIMIT" --requeue
            --output="$LOGD/${PRESET}_${name}_%A_%a.out"
            --error="$LOGD/${PRESET}_${name}_%A_%a.err")
  # CPU-only phases cannot use --cpus-per-gpu.
  if [ "$gpus" -gt 0 ]; then
    sb+=(--gpus-per-node="$gpus" --cpus-per-gpu=8)
  else
    sb+=(--cpus-per-task=8)
  fi
  [ -n "$EXCLUDE" ] && sb+=(--exclude="$EXCLUDE")
  [ -n "$array_arg" ] && sb+=("$array_arg")
  [ -n "$dep_arg" ] && sb+=("$dep_arg")
  sb+=(--wrap="$body")
  # A dry run prints the job instead and returns a placeholder id.
  if [ "$DRY" -eq 1 ]; then
    echo "  [dry] $name  width=$width dep=$dep  phase=$phase" >&2
    echo "dry$name"
    return
  fi
  local jid
  # submit runs in a command-substitution subshell, so propagate failure with return.
  jid=$("${sb[@]}") || { echo "FATAL: sbatch failed for $name" >&2; return 1; }
  echo "$jid"
}

# Cancel this invocation's partial DAG if a later submission fails.
SUBMITTED_JOBS=()
remember_job() { [ "$DRY" -eq 1 ] || SUBMITTED_JOBS+=("$1"); }
cleanup_partial_dag() {
  local rc=$?
  if [ "$rc" -ne 0 ] && [ "$DRY" -eq 0 ] && [ "${#SUBMITTED_JOBS[@]}" -gt 0 ]; then
    echo "FATAL: submission stopped; cancelling this partial DAG: ${SUBMITTED_JOBS[*]}" >&2
    scancel "${SUBMITTED_JOBS[@]}" || \
      echo "WARNING: scancel failed; run: scancel ${SUBMITTED_JOBS[*]}" >&2
  fi
}
trap cleanup_partial_dag EXIT

# Verifier setup: prompts (CPU) writes the disjoint prompt slices, clean generates unwatermarked teacher traces,
# and warmup trains the probe theta_ref on them.
A=$(submit setup 0 - 0 prompts) || exit 1
remember_job "$A"
A2=$(submit clean 0 "$A" 1 clean) || exit 1
remember_job "$A2"
A3=$(submit warmup 0 "$A2" 1 warmup) || exit 1
remember_job "$A3"
echo "  A setup=$A  clean=$A2  warmup=$A3"

# One task per student: wm_train generates traces under its key, distill trains the student on them, and query
# has it answer the query prompts in the teacher's chat template and system prompt, then dumps its gradient g-bar.
# distill also waits for warmup, so query, which needs theta_ref, cannot start before it exists.
B=$(submit wmtrain "$N_STU" "$A" 1 wm_train) || exit 1
remember_job "$B"
C=$(submit distill "$N_STU" "$B:$A3" 1 distill) || exit 1
remember_job "$C"
H=$(submit query   "$N_STU" "$C" 1 query) || exit 1
remember_job "$H"
echo "  B wm_train=$B  C distill=$C  H query=$H"

# One task per candidate key: wm_bank generates the teacher's traces under that key on held-out prompts, bank turns
# them into a xi_k shard, and merge (CPU) stacks the shards into one bank.
D=$(submit wmbank "$N_KEYS" "$A" 1 wm_bank) || exit 1
remember_job "$D"
E=$(submit bank   "$N_KEYS" "$D:$A3" 1 bank) || exit 1
remember_job "$E"
F=$(submit merge  0 "$E" 0 merge) || exit 1
remember_job "$F"
echo "  D wm_bank=$D  E bank=$E  F merge=$F"

# One task per clean (model, temperature) cell: its gradient joins the clean pool that de-hub is fitted on.
G=$(submit pool "$N_CELLS" "$A3" 1 pool) || exit 1
remember_job "$G"
echo "  G pool=$G"

# TextSeal baseline (CPU): phi builds the per-key phi corpora; baseline then scores each suspect's query text.
J=$(submit phi "$N_KEYS" "$D" 0 baseline) || exit 1
remember_job "$J"
K=$(submit baseline "$N_STU" "$J:$H" 0 baseline) || exit 1
remember_job "$K"
echo "  J phi=$J  K baseline=$K"

# score (CPU) needs the bank, the clean pool, the suspects' gradients and the baseline; it writes the results.
I=$(submit score 0 "$F:$G:$H:$K" 0 score) || exit 1
remember_job "$I"
# Every job is submitted: disarm the partial-DAG cleanup.
trap - EXIT
echo "  I score=$I"

echo
if [ "$DRY" -eq 1 ]; then
  echo "DRY RUN — nothing submitted. Drop --dry-run to go."
else
  echo "Submitted. Watch:  squeue -u \$USER -n dd_${PRESET}_setup,dd_${PRESET}_score"
  echo "Result:            under $OUT_ROOT/$PRESET[/__on_<domain>]/results/results_ng*.json"
  echo "Logs:              $LOGD/${PRESET}_*"
fi
