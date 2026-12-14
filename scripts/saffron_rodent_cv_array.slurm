#!/bin/bash
#SBATCH --job-name=rodent_cv
#SBATCH --account=stf
#SBATCH --partition=ckpt
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=2080ti:1
#SBATCH --mem=20G
#SBATCH --time=08:00:00
#SBATCH --output=logs_output/rodent_cv_%A_%a.out
#SBATCH --error=logs_error/rodent_cv_%A_%a.err
#SBATCH --array=0-11                # 3 preparations x 4 folds; with another N_FOLDS use --array=0-$((3 * N_FOLDS - 1))

# Mice vs rat with cross-validation by ANIMAL: the same test as the fluorescent runs with
# --split_by sample. Every image of one animal is on the same side of the split, so the score
# says how well the CNN does on animals it has never seen. (The earlier rodent_li runs split
# by image, so the same animals were in training and validation.)
#
# Animals come from the file names (build_metadata.animal_id, the "animal" column of
# metadata.csv): 12 mice (p12, p45) and 12 rats (p13, p70). Each fold validates on about
# 3 mice and 3 rats; over the 4 folds every animal is validated once. The .out file lists
# the validation animals of the fold ("Validation fold k of 4: animals ...").
#
# Task T trains preparation PREPS[T / N_FOLDS] on fold T % N_FOLDS
# (0-3 = as stored, 4-7 = brightness equalised, 8-11 = Li-threshold masks).
# Submit from scripts/:
#     sbatch saffron_rodent_cv_array.slurm
#
# Brightness baseline, the same folds (CPU only, a few minutes each; run from the saffron folder):
#     python scripts/shortcut_baseline.py --classes rodent --split_by animal --n_folds 4
#     python scripts/shortcut_baseline.py --classes rodent --split_by animal --n_folds 4 --equalize
#     python scripts/shortcut_baseline.py --classes rodent --split_by animal --n_folds 4 --li_threshold
# -> shortcut_baseline_rodent[_equalized|_li]_animal4fold.txt
#
# When all tasks have finished, pool the folds of each preparation (the "sample" column = animal).
# One call per preparation: all three read the same data folder, and pool_folds.py groups by data
# folder, class set and stage, so task* in one call would mix the preparations into one result.
#     python scripts/pool_folds.py predictions/job<jobid>_task{0,1,2,3}_stage2.csv -o pooled_<jobid>_stored.txt
#     python scripts/pool_folds.py predictions/job<jobid>_task{4,5,6,7}_stage2.csv -o pooled_<jobid>_equalized.txt
#     python scripts/pool_folds.py predictions/job<jobid>_task{8,9,10,11}_stage2.csv -o pooled_<jobid>_li.txt
# and plot one preparation's 4 folds (plot_runs.py takes at most 8 runs):
#     python plot_runs.py logs_error/rodent_cv_<jobid>_{0,1,2,3}.err -o rodent_cv_<jobid>_stored.png
#
# Settings are those of saffron_rodent_li_array.slurm, so the image-split results compare directly.
# Two classes: guessing gives balanced accuracy 0.50.

N_FOLDS=${N_FOLDS:-4}

echo 'sourcing bashrc'
source ~/.bashrc
conda activate contrastive_ml

echo "Job started on $(hostname) | Array Task ID: $SLURM_ARRAY_TASK_ID"

cd /gscratch/cheme/agolan/saffron

PREPS=(
    ""                  # 0: images as stored
    "--equalize"        # 1: brightness equalised
    "--li_threshold"    # 2: Li-threshold masks
)
PREP=${PREPS[$((SLURM_ARRAY_TASK_ID / N_FOLDS))]}
FOLD=$((SLURM_ARRAY_TASK_ID % N_FOLDS))
if [ "${SLURM_ARRAY_TASK_COUNT:-0}" -ne $((3 * N_FOLDS)) ]; then
    echo "WARNING: N_FOLDS=$N_FOLDS needs --array=0-$((3 * N_FOLDS - 1)); this array has ${SLURM_ARRAY_TASK_COUNT:-?} tasks"
fi
echo "Run settings: preparation '${PREP:-as stored}', fold $FOLD of $N_FOLDS"

python scripts/supconloss_test_old.py \
    --classes=rodent \
    --split_by=animal \
    --n_folds=$N_FOLDS \
    --fold=$FOLD \
    --stage1_epochs=100 \
    --epochs=15 \
    --batch_size=128 \
    --ce_weight=0.5 \
    $PREP
