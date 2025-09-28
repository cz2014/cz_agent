#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=qe_%j.out
#SBATCH --error=qe_%j.err
#SBATCH --job-name=qe_job
#SBATCH --job-name=qe_calculation
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --partition=normal
#SBATCH --account=cz2014

# Load required modules
module load quantum-espresso/7.0

# Set environment variables
export OMP_NUM_THREADS=1

# Initialize taskspace
date
echo "Starting QE calculations..."

# QE calculation commands
# Command 1
srun -n 16 pw.x -input scf-mos2.in > scf-mos2.out
if [ $? -ne 0 ]; then
    echo "ERROR: Command 1 failed"
    echo "Continuing..."
fi


# Cleanup temporary files
rm -rf *.save *.wfc* *.igk*

echo "All calculations completed"
date