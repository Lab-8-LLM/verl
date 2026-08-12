#!/usr/bin/env bash
set -x

# cd verl
# pip3 install -e .[vllm]
# # pip3 install --no-deps -e .
# cd ..
###for table reward###
# pip install sacrebleu
# pip3 install rouge-score
###for table reward###

nvidia-smi topo -m

OUTPUT_PATH=/dev/shm

# OUTPUT_PATH=""
# CACHE_PATH=""
# WANDB_API_KEY=""

# for arg in "$@"; do
#   case $arg in
#     OUTPUT_PATH=*)
#       OUTPUT_PATH="${arg#*=}"
#       ;;
#     CACHE_PATH=*)
#       CACHE_PATH="${arg#*=}"
#       ;;
#     WANDB_API_KEY=*)
#       WANDB_API_KEY="${arg#*=}"
#       ;;
#     *)
#       echo "Unknown option: $arg"
#       exit 1
#       ;;
#   esac
# done

MODEL_PATH=google/gemma-4-E2B-it
# MODEL_PATH=Qwen/Qwen3-0.6B
REPO_ID=drc-8/test-gemma-4-E2B-it-verl
# REPO_ID=drc-8/test-qwen

nproc_per_gpu=8 #32
nnodes=1
ngpu_per_node=1
total_procs=$(( nproc_per_gpu * nnodes * ngpu_per_node ))
mini_batch_size=$(( total_procs ))

ppo_max_token_len_per_gpu=$((512 * 4)) #1024 * 64
max_num_batched_tokens=$((512 * 4)) # 1024 * 64
actor_rollout_log_prob_len_per_gpu=$((512 * 4)) #1024 * 160

loss_agg_mode="token-mean"

# python dataset/drc_citation.py --local_dir data/citation
# python dataset/gsm8k.py --local_dir data/gsm8k

if [ -n "${CACHE_PATH}" ]; then
  export HF_HOME="${CACHE_PATH}"
fi

export TMPDIR=/tmp

# 機密一律從 .germ.env 讀，不要寫死在這個檔案裡。兩個理由：
#  1. upload_hf.py 會把這支腳本當成 run.sh 上傳到 HF，token 寫在裡面會被 HF 的
#     機密掃描擋掉整個 commit (BadRequestError: contains valid Hugging Face secrets)
#  2. 檔案開頭的 set -x 會把每個賦值印進 job log，寫死等於每跑一次就洩漏一次
# .germ.env 已列在 .gitignore；upload_hf.py 讀的也是同一個檔。
_ARG_WANDB_API_KEY="${WANDB_API_KEY}"   # job 參數帶進來的值，可能為空

set +x                                  # 以下不要進 log
if [ -f .germ.env ]; then
  set -a
  . ./.germ.env
  set +a
fi
if [ -n "${_ARG_WANDB_API_KEY}" ]; then # job 參數優先於 .germ.env
  export WANDB_API_KEY="${_ARG_WANDB_API_KEY}"
fi
: "${HF_TOKEN:?not set - put it in .germ.env}"
: "${WANDB_API_KEY:?not set - put it in .germ.env or pass as job arg}"
set -x

# 本地 metrics logger：wandb 無額度、mlflow server（10.136.x）從 pod 連不到，
# 改用 verl FileLogger 把每步 metrics 寫成 jsonl，放 OUTPUT_PATH 下，
# 訓練結束由 upload_hf.py 一併推到 HF repo 的 metrics/，再從本地撈回畫圖。
# 注意：FileLogger 用 VERL_FILE_LOGGER_PATH 時不會自動建父目錄，需先 mkdir。
METRICS_DIR=${OUTPUT_PATH}/metrics
mkdir -p ${METRICS_DIR}
export VERL_FILE_LOGGER_PATH=${METRICS_DIR}/train_metrics.jsonl

export HF_HUB_DOWNLOAD_TIMEOUT=60
export HF_HUB_ETAG_TIMEOUT=30

# export NCCL_DEBUG=INFO
# data.custom_cls.path=dataset/dataset.py \
# data.custom_cls.name=CombinedRLHFDataset \
# actor_rollout_ref.actor.ulysses_sequence_parallel_size=2 \
# actor_rollout_ref.model.enable_activation_offload=True
unset ROCR_VISIBLE_DEVICES

# 訓練啟動時兩個 WorkerDict 會各自呼叫 from_pretrained 抓模型，搶同一組 HF 檔案鎖；
# 而私有 repo 的 Xet 內容不能被 CDN 快取，只能直連 cas-bridge.xethub.hf.co 源站
# (公開 repo 走 us.aws.cdn.hf.co 的 CloudFront，所以換公開模型就不會卡)。
#
# hf_xet 的底層是 Rust binary，Python 的 HF_HUB_DOWNLOAD_TIMEOUT 透傳不進去，
# 卡住時沒有任何逾時會把它砍掉 —— 曾卡在 `Fetching 4 files: 1/4` 一整天。
# 更糟的是 session 被硬砍後 CAS store 會處於不一致狀態，下次啟動直接清掉重來
# (實測 attempt 2 從已抓好的 8/13 退回 0/13)，所以「timeout+重試」對 Xet 無效。
#
# 對策：HF_HUB_DISABLE_XET=1 強制退回 legacy HTTP/LFS 路徑。好處是
#   1. HF_HUB_DOWNLOAD_TIMEOUT 重新生效；
#   2. 支援標準 HTTP Range 續傳，重試時能接續而不是從頭。
# 因為會續傳，改用短逾時多次數（掛 10 分鐘就砍掉重連，而非空等）。
# cache 已經熱的話這段幾秒就過。
#
# 只在這個預抓子進程關 Xet（行內 env，不 export）：卡點只在下載這一步，
# 預抓完 cache 已熱，verl 的 from_pretrained 只讀 cache；結尾 upload_hf.py
# 仍走 Xet 預設路徑不受影響。
for attempt in $(seq 1 8); do
    if HF_HUB_DISABLE_XET=1 timeout 600 python -c "
from huggingface_hub import snapshot_download
snapshot_download('${MODEL_PATH}')
"; then
        echo "model cache ready (attempt ${attempt})"
        break
    fi
    echo "download attempt ${attempt} failed or timed out"
    if [ "${attempt}" = "8" ]; then
        echo "model download failed after 8 attempts"
        exit 1
    fi
done


python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=examples/data_preprocess/data/gsm8k/train.parquet \
    data.val_files=examples/data_preprocess/data/gsm8k/test.parquet \
    data.train_batch_size=${total_procs} \
    data.max_prompt_length=512 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.shuffle=False \
    data.return_multi_modal_inputs=False \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=32 \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.model.exclude_modules='.*vision.*|.*audio.*' \
    actor_rollout_ref.model.use_liger=True \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ppo_max_token_len_per_gpu} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${actor_rollout_log_prob_len_per_gpu} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${mini_batch_size} \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.strategy="fsdp2" \
    actor_rollout_ref.actor.fsdp_config.forward_prefetch=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=False \
    actor_rollout_ref.model.enable_activation_offload=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    +actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap=[Gemma4TextDecoderLayer] \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ngpu_per_node} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=${max_num_batched_tokens} \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.n=3 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    ray_kwargs.ray_init.num_cpus=24 \
    trainer.critic_warmup=0 \
    trainer.val_before_train=False \
    trainer.default_local_dir=${OUTPUT_PATH} \
    trainer.logger='["console","file"]' \
    trainer.project_name='verl_grpo_testing' \
    trainer.experiment_name=${REPO_ID} \
    trainer.n_gpus_per_node=${ngpu_per_node} \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.test_freq=5 \
    trainer.total_training_steps=20 \
    trainer.total_epochs=5 

SCRIPT_PATH="$(realpath "${BASH_SOURCE[0]}")"


# verl 新版訓練時不再輸出 lora_adapter/，要事後從 FSDP 分片抽出來。
# 不用官方的 model_merger，因為它會順便寫出還原後的全量 base model，
# 而 OUTPUT_PATH 是 /dev/shm (tmpfs，佔 RAM) 裝不下。
LATEST_STEP_DIR=$(ls -d ${OUTPUT_PATH}/global_step_* | sort -V | tail -1)
ADAPTER_PATH=${OUTPUT_PATH}/adapter

python export_lora_adapter.py \
    --local_dir ${LATEST_STEP_DIR}/actor \
    --target_dir ${ADAPTER_PATH} \
    --lora_rank ${LORA_RANK} \
    --lora_alpha ${LORA_ALPHA} \
    --base_model ${MODEL_PATH} || exit 1

python upload_hf.py \
    --path ${OUTPUT_PATH} \
    --adapter_path ${ADAPTER_PATH} \
    --repo_id ${REPO_ID} \
    --config_path ${SCRIPT_PATH} \
    --val_dumps_path ${OUTPUT_PATH}/val_dumps \
    --rollout_dumps_path ${OUTPUT_PATH}/rollout_dumps \
    --metrics_path ${OUTPUT_PATH}/metrics