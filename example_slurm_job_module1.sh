#!/bin/bash
#SBATCH --job-name=module1_cm
#SBATCH --output=logs/module1_%j.out
#SBATCH --error=logs/module1_%j.err
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

# Example SLURM job script for Module 1 (CM-XGBoost with Chaos)
# This is the most computationally intensive module
# Adjust resources for other modules (less for modules 2-4)

echo "=========================================="
echo "Job: Module 1 - CM-XGBoost (Chaos)"
echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"
echo "=========================================="

# Load required modules
module load python/3.8
module load anaconda3

# Activate virtual environment if needed
# source /path/to/venv/bin/activate

# Create output directory
mkdir -p module_outputs logs

# Run module
python module1_cm_chaos.py

# Check if output was created
if [ -f "module_outputs/module1_cm_chaos_results.pkl" ]; then
    echo "✅ Module 1 completed successfully!"
else
    echo "❌ Module 1 failed - check logs"
    exit 1
fi

echo "=========================================="
echo "End time: $(date)"
echo "=========================================="
