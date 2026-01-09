#!/bin/bash
# Master SLURM Submission Script
# This script submits all jobs with proper dependencies

echo "=========================================="
echo "Master SLURM Job Submission Script"
echo "=========================================="

# Create logs directory
mkdir -p logs

# Step 1: Submit preprocessing job
echo "[1/3] Submitting preprocessing job..."
PREP_JOB=$(sbatch --parsable example_slurm_job_preprocessing.sh)
echo "  Job ID: $PREP_JOB"

# Step 2: Submit algorithm modules (dependent on preprocessing)
echo "[2/3] Submitting algorithm modules (depends on preprocessing)..."

# Module 1: CM-XGBoost (Chaos) - Most intensive
MOD1_JOB=$(sbatch --parsable --dependency=afterok:$PREP_JOB \
    --job-name=module1_cm \
    --output=logs/module1_%j.out \
    --error=logs/module1_%j.err \
    --time=01:00:00 \
    --cpus-per-task=8 \
    --mem=32G \
    --wrap="python module1_cm_chaos.py")
echo "  Module 1 Job ID: $MOD1_JOB"

# Module 2: Standard XGBoost
MOD2_JOB=$(sbatch --parsable --dependency=afterok:$PREP_JOB \
    --job-name=module2_xgb \
    --output=logs/module2_%j.out \
    --error=logs/module2_%j.err \
    --time=00:30:00 \
    --cpus-per-task=8 \
    --mem=16G \
    --wrap="python module2_xgboost.py")
echo "  Module 2 Job ID: $MOD2_JOB"

# Module 3: Random Forest
MOD3_JOB=$(sbatch --parsable --dependency=afterok:$PREP_JOB \
    --job-name=module3_rf \
    --output=logs/module3_%j.out \
    --error=logs/module3_%j.err \
    --time=00:20:00 \
    --cpus-per-task=8 \
    --mem=16G \
    --wrap="python module3_randomforest.py")
echo "  Module 3 Job ID: $MOD3_JOB"

# Module 4: Logistic Regression
MOD4_JOB=$(sbatch --parsable --dependency=afterok:$PREP_JOB \
    --job-name=module4_lr \
    --output=logs/module4_%j.out \
    --error=logs/module4_%j.err \
    --time=00:15:00 \
    --cpus-per-task=4 \
    --mem=8G \
    --wrap="python module4_logistic.py")
echo "  Module 4 Job ID: $MOD4_JOB"

# Module 5: CM-XGBoost (No Chaos)
MOD5_JOB=$(sbatch --parsable --dependency=afterok:$PREP_JOB \
    --job-name=module5_cm_nochaos \
    --output=logs/module5_%j.out \
    --error=logs/module5_%j.err \
    --time=01:00:00 \
    --cpus-per-task=8 \
    --mem=32G \
    --wrap="python module5_cm_nochaos.py")
echo "  Module 5 Job ID: $MOD5_JOB"

# Step 3: Submit final aggregation (depends on all modules)
echo "[3/3] Submitting final aggregation job (depends on all modules)..."
FINAL_JOB=$(sbatch --parsable \
    --dependency=afterok:$MOD1_JOB:$MOD2_JOB:$MOD3_JOB:$MOD4_JOB:$MOD5_JOB \
    --job-name=final_aggregation \
    --output=logs/final_%j.out \
    --error=logs/final_%j.err \
    --time=00:15:00 \
    --cpus-per-task=2 \
    --mem=8G \
    --wrap="python final_aggregation.py")
echo "  Final Job ID: $FINAL_JOB"

echo ""
echo "=========================================="
echo "All jobs submitted successfully!"
echo "=========================================="
echo ""
echo "Job Dependencies:"
echo "  Preprocessing: $PREP_JOB"
echo "  └─> Modules: $MOD1_JOB, $MOD2_JOB, $MOD3_JOB, $MOD4_JOB, $MOD5_JOB"
echo "      └─> Final Aggregation: $FINAL_JOB"
echo ""
echo "Monitor jobs with: squeue -u $USER"
echo "Check logs in: logs/"
echo ""
echo "Estimated completion time: ~1-2 hours"
echo "=========================================="

# Create a status check script
cat > check_status.sh << 'EOF'
#!/bin/bash
echo "Job Status Check"
echo "================"
squeue -u $USER
echo ""
echo "Completed Jobs:"
echo "================"
ls -lh module_outputs/*.pkl 2>/dev/null | wc -l | xargs echo "Module outputs:"
ls -lh final_outputs/*.csv 2>/dev/null | wc -l | xargs echo "Final tables:"
ls -lh final_outputs/*.png 2>/dev/null | wc -l | xargs echo "Final figures:"
if [ -f "analysis_results_complete.zip" ]; then
    echo "✅ Final archive created!"
else
    echo "⏳ Final archive not yet created"
fi
EOF

chmod +x check_status.sh
echo "Created check_status.sh - run it to check progress"
echo ""
