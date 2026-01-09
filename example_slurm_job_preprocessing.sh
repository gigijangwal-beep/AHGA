#!/bin/bash
#SBATCH --job-name=preprocessing
#SBATCH --output=logs/preprocessing_%j.out
#SBATCH --error=logs/preprocessing_%j.err
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

# Example SLURM job script for preprocessing
# Adjust resource requirements based on your dataset size

echo "=========================================="
echo "Job: Preprocessing"
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"
echo "=========================================="

# Load required modules (adjust for your HPC environment)
module load python/3.8
module load anaconda3

# Activate virtual environment if needed
# source /path/to/venv/bin/activate

# Create logs directory
mkdir -p logs

# Run preprocessing
python -c "
from preprocessing_module import DataPreprocessor
p = DataPreprocessor()
p.preprocess_all()
p.save_preprocessed_data()
print('Preprocessing complete!')
"

echo "=========================================="
echo "End time: $(date)"
echo "=========================================="
