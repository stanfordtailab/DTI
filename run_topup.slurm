#!/bin/bash
#SBATCH --job-name=b0_correction
#SBATCH --output=b0_correction_%A_%a.out
#SBATCH --error=b0_correction_%A_%a.err
#SBATCH --account=your_account
#SBATCH --partition=your_partition
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120000M
#SBATCH --time=24:00:00

export FSLOUTPUTTYPE=NIFTI_GZ

# Subject list: one subject ID per line, no header or blank lines.
# Defaults to subject_list.txt in the directory the job was submitted from;
# set SUBJECT_LIST=/path/to/list.txt when submitting to use another file.
SUBJECT_LIST="${SUBJECT_LIST:-$SLURM_SUBMIT_DIR/subject_list.txt}"

if [ -z "$SLURM_ARRAY_TASK_ID" ]; then
    echo "Error: SLURM_ARRAY_TASK_ID is not set; submit with sbatch --array=1-N" >&2
    exit 1
fi

if [ ! -f "$SUBJECT_LIST" ]; then
    echo "Error: subject list not found: $SUBJECT_LIST" >&2
    exit 1
fi

# Array task k reads line k of the list (one-based)
SUBJECT_ID=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$SUBJECT_LIST")

if [ -z "${SUBJECT_ID//[[:space:]]/}" ]; then
    echo "Error: line $SLURM_ARRAY_TASK_ID of $SUBJECT_LIST is missing or blank" >&2
    exit 1
fi

echo "Processing subject: $SUBJECT_ID"

python -u b0_correction.py "$SUBJECT_ID"

echo "Done B0 correction!"
