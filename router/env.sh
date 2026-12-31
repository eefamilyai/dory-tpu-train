# source from /workspace/speed/router on the TPU VM. One chip (1).
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 ALLOW_MULTIPLE_LIBTPU_LOAD=1 PYTHONUNBUFFERED=1
export TPU_VISIBLE_DEVICES=1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_BOUNDS=1,1,1 TPU_PROCESS_PORT=8477
export PYTHONPATH=/workspace/code/tokamax_dory:/workspace/speed/router/lib
export TOKAMAX_KDA_ALIGN_K=0 TOKAMAX_KDA_ALIGN_V=0 TOKAMAX_KDA_NATIVE_OUT=1
export HF_DATASETS_CACHE=/workspace/speed/router/hf/datasets HF_HUB_CACHE=/workspace/speed/router/hf/hub
export DORY_DECONTAM_CACHE=/workspace/speed/router/decontam_ngrams.bin
export OMP_NUM_THREADS=16
PY="prlimit --as=200000000000 $HOME/venv312/bin/python"
