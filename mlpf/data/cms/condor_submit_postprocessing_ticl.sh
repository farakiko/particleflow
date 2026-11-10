universe = vanilla
executable = wrapper_postprocessing_ticl.sh
arguments = $(Process) all_0pu_nano_v0.txt
getenv = TRUE
output = logs/post_$(Process).out
error  = logs/post_$(Process).err
log    = logs/post_build.log
transfer_input_files = postprocessing_ticl_nopu_nano_v2.py, all_0pu_nano_v0.txt
transfer_output_files = ""
notification = never
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
+JobFlavour = "tomorrow"
# 68079 files in all_0pu_nano_v0.txt / 50 per job (FILES_PER_JOB in the wrapper) = 1362 jobs
Queue 1362
