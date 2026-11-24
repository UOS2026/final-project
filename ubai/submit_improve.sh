#!/bin/bash
# Run from ~/ailab_final:  bash ubai/submit_improve.sh
# smoke (GPU) -> CPU array + TabPFN (start only if the smoke passed) -> post-hoc
set -e
cd ~/ailab_final && mkdir -p logs results/improve
S=$(sbatch --parsable ubai/improve_smoke.sbatch)
C=$(sbatch --parsable --dependency=afterok:$S ubai/improve_cpu.sbatch)
G=$(sbatch --parsable --dependency=afterok:$S ubai/improve_gpu.sbatch)
P=$(sbatch --parsable --dependency=afterok:$C:$G ubai/improve_posthoc.sbatch)
echo "smoke $S | cpu $C | gpu $G | posthoc $P"
