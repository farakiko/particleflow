#!/bin/bash
JOB_INDEX=$1
FILENAME=$2

export VO_CMS_SW_DIR=/cvmfs/cms.cern.ch
export SCRAM_ARCH=slc7_amd64_gcc10
source /cvmfs/cms.cern.ch/cmsset_default.sh
source /cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh
source ${MLPF_VENV:-/afs/cern.ch/work/f/fmokhtar/private/mlpf_env}/bin/activate
# output dir on eos (getenv = TRUE in the .sub, so export EOS_PATH before condor_submit to override)
EOS_PATH=${EOS_PATH:-/eos/user/f/fmokhtar/mlpf/phase2/data/pkl_nano_v2_nogsf}

echo "Starting job on $(date)"
echo "Running on: $(uname -a)"
echo "JOB_INDEX=${JOB_INDEX}"

FILES_PER_JOB=50
START=$(( JOB_INDEX * FILES_PER_JOB + 1 ))
END=$(( START + FILES_PER_JOB - 1 ))
echo "Processing lines ${START} to ${END}"

# Extract the files for this job into a temporary input list
TMPLIST="input_job_${JOB_INDEX}.txt"
sed -n "${START},${END}p" "${FILENAME}" > "${TMPLIST}"

if [ ! -s "${TMPLIST}" ]; then
    echo "No files found for job index ${JOB_INDEX}, exiting."
    exit 0
fi

cat "${TMPLIST}"

OUTPUT="ticl_nano_nopu_nogsf_${JOB_INDEX}.pkl"

# one pkl per job (no --events-per-pkl), like pkl_output_v2; one worker, since condor gives one core
python3 postprocessing_ticl_nopu_nano_v2.py \
    --input "${TMPLIST}" \
    --output "${OUTPUT}" \
    --num-workers 1

# the script returns 0 even when it writes nothing (e.g. missing input files)
if [ $? -ne 0 ] || [ ! -f "${OUTPUT}" ]; then
    echo "ERROR: postprocessing failed"
    exit 1
fi

# Copy output to EOS
xrdcp -f "${OUTPUT}" "root://eosuser.cern.ch/${EOS_PATH}/${OUTPUT}"
if [ $? -eq 0 ]; then
    echo "xrdcp succeeded for ${OUTPUT}, removing."
    rm -f "${OUTPUT}"
else
    echo "ERROR: xrdcp failed for ${OUTPUT}"
    exit 1
fi

rm -f "${TMPLIST}"
echo "Job ${JOB_INDEX} done on $(date)"
