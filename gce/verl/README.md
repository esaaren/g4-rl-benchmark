This quick guide will walk you through running verl on a single G4 (RTX PRO 6000) VM on GCP.


# 1. Exports 
```bash
export VM_NAME=generic-g4-test
export PROJECT=
export REGION=us-central1
export ZONE=us-central1-f
```


# 2. Create RTX PRO 6000 (G4) VM
```bash
gcloud compute instances create $VM_NAME \
    --project=$PROJECT \
    --zone=$ZONE \
    --machine-type=g4-standard-384 \
    --network-interface=network-tier=PREMIUM,stack-type=IPV4_ONLY,subnet=default \
    --metadata=enable-osconfig=TRUE,enable-oslogin=true \
    --maintenance-policy=TERMINATE \
    --provisioning-model=STANDARD \
    --service-account=9452062936-compute@developer.gserviceaccount.com \
    --scopes=https://www.googleapis.com/auth/devstorage.read_only,https://www.googleapis.com/auth/logging.write,https://www.googleapis.com/auth/monitoring.write,https://www.googleapis.com/auth/service.management.readonly,https://www.googleapis.com/auth/servicecontrol,https://www.googleapis.com/auth/trace.append \
    --accelerator=count=8,type=nvidia-rtx-pro-6000 \
    --create-disk=auto-delete=yes,boot=yes,device-name=$VM_NAME,disk-resource-policy=projects/$PROJECT/regions/$REGION/resourcePolicies/default-schedule-1,image=projects/ubuntu-os-accelerator-images/global/images/ubuntu-accelerator-2404-amd64-with-nvidia-580-v20260225,mode=rw,provisioned-iops=21000,provisioned-throughput=2400,size=3000,type=hyperdisk-balanced \
    --no-shielded-secure-boot \
    --shielded-vtpm \
    --shielded-integrity-monitoring \
    --reservation-affinity=any 
```

# 3. SSH into the newly created VM
```bash
gcloud compute ssh --zone "$ZONE" "$VM_NAME" --project "$PROJECT"
```

# 4. Docker and NVIDIA Container toolkit setup 

```bash
sudo apt update
sudo apt install ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

sudo tee /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Signed-By: /etc/apt/keyrings/docker.asc
EOF

sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

sudo apt-get update && sudo apt-get install -y --no-install-recommends \
   ca-certificates \
   curl \
   gnupg2

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
  && curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update

export NVIDIA_CONTAINER_TOOLKIT_VERSION=1.18.2-1
  sudo apt-get install -y \
      nvidia-container-toolkit=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
      nvidia-container-toolkit-base=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
      libnvidia-container-tools=${NVIDIA_CONTAINER_TOOLKIT_VERSION} \
      libnvidia-container1=${NVIDIA_CONTAINER_TOOLKIT_VERSION}


sudo nvidia-ctk runtime configure --runtime=docker

sudo systemctl restart docker

sudo nvidia-ctk config --set nvidia-container-cli.no-cgroups --in-place

```

# 5. Run a verl container 

```bash
sudo docker run --runtime=nvidia --gpus all \
    --net=host \
    --shm-size="10g" \
    --cap-add=SYS_ADMIN \
    -v $(pwd):/workspace/verl \
    -w /workspace/verl \
    --rm -it \
    --entrypoint /bin/bash \
    verlai/verl:vllm011.latest
```

# 6. Clone verl and install dependencies 

```bash
git clone https://github.com/volcengine/verl && cd verl
pip3 install --no-deps -e .
```

# 7. Process GSM8K data
```bash
python examples/data_preprocess/gsm8k.py --local_save_dir /data/gsm8k
```


# 7. Download Qwen model 
```bash
python3 -c "import transformers; transformers.pipeline('text-generation', model='Qwen/Qwen2.5-0.5B-Instruct')"
```

# 8. Run 1 epoch of GRPO training 
```bash
python3 -m verl.trainer.main_ppo \
        data.train_files=/data/gsm8k/train.parquet \
        data.val_files=/data/gsm8k/test.parquet \
        data.train_batch_size=256 \
        data.max_prompt_length=512 \
        data.max_response_length=512 \
        actor_rollout_ref.model.path=Qwen/Qwen2.5-0.5B-Instruct \
        actor_rollout_ref.actor.optim.lr=1e-5 \
        actor_rollout_ref.actor.ppo_mini_batch_size=256 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=64 \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
        actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
        actor_rollout_ref.actor.strategy=fsdp2 \
        algorithm.kl_ctrl.kl_coef=0.001 \
        trainer.logger=console \
        trainer.val_before_train=False \
        trainer.n_gpus_per_node=8 \
        trainer.nnodes=1 \
        trainer.save_freq=10 \
        trainer.test_freq=10 \
        algorithm.adv_estimator=grpo \
        actor_rollout_ref.rollout.n=8 \
        trainer.total_epochs=1
```

We should see step level training data after the initial setup:

```bash
(TaskRunner pid=87752) step:47 - global_seqlen/min:67921 - global_seqlen/max:82389 - global_seqlen/minmax_diff:14468 - global_seqlen/balanced_min:74220 - global_seqlen/balanced_max:74221 - global_seqlen/mean:74220.125 - actor/entropy:0.0751952975988388 - perf/mfu/actor_infer:0 - actor/pg_loss:0.0016565287041885313 - actor/kl_loss:0.0 - actor/pg_clipfrac:0.0 - actor/ppo_kl:0.0 - actor/pg_clipfrac_lower:0.0 - actor/grad_norm:0.5897073745727539 - perf/mfu/actor:0.0 - perf/max_memory_allocated_gb:44.81027269363403 - perf/max_memory_reserved_gb:45.697265625 - perf/cpu_memory_used_gb:99.12485122680664 - actor/lr:1e-05 - training/global_step:47 - training/epoch:1 - critic/score/mean:0.552734375 - critic/score/max:1.0 - critic/score/min:0.0 - critic/rewards/mean:0.552734375 - critic/rewards/max:1.0 - critic/rewards/min:0.0 - critic/advantages/mean:-0.008359181694686413 - critic/advantages/max:2.4748666286468506 - critic/advantages/min:-2.4748666286468506 - critic/returns/mean:-0.008359181694686413 - critic/returns/max:2.4748666286468506 - critic/returns/min:-2.4748666286468506 - response_length/mean:185.47314453125 - response_length/max:512.0 - response_length/min:74.0 - response_length/clip_ratio:0.0087890625 - response_length_non_aborted/mean:185.47314453125 - response_length_non_aborted/max:512.0 - response_length_non_aborted/min:74.0 - response_length_non_aborted/clip_ratio:0.0087890625 - response/aborted_ratio:0.0 - prompt_length/mean:104.44921875 - prompt_length/max:199.0 - prompt_length/min:67.0 - prompt_length/clip_ratio:0.0 - num_turns/min:2 - num_turns/max:2 - num_turns/mean:2.0 - timing_s/start_profile:2.075999987027899e-05 - timing_s/agent_loop/num_preempted/min:-1 - timing_s/agent_loop/num_preempted/max:-1 - timing_s/agent_loop/num_preempted/mean:-1.0 - timing_s/agent_loop/generate_sequences/min:1.2362589019999177 - timing_s/agent_loop/generate_sequences/max:4.4943504779998875 - timing_s/agent_loop/generate_sequences/mean:2.4795605473730484 - timing_s/agent_loop/tool_calls/min:0.0 - timing_s/agent_loop/tool_calls/max:0.0 - timing_s/agent_loop/tool_calls/mean:0.0 - timing_s/agent_loop/slowest/generate_sequences:4.4943504779998875 - timing_s/agent_loop/slowest/tool_calls:0.0 - timing_s/agent_loop/slowest/prompt_length:96 - timing_s/agent_loop/slowest/response_length:512 - timing_s/agent_loop/slowest/num_preempted:-1 - timing_s/gen:5.486045196000077 - timing_s/reward:1.5690000054746633e-05 - timing_s/old_log_prob:2.134304931000088 - timing_s/adv:0.019957009999870934 - timing_s/update_actor:3.2865425850000065 - timing_s/update_weights:3.3502377539998633 - timing_s/step:14.409698112999877 - timing_s/stop_profile:2.5129999812634196e-05 - timing_per_token_ms/update_actor:0.005535127071330058 - timing_per_token_ms/gen:0.01444270011504592 - timing_per_token_ms/adv:3.361118362417022e-05 - perf/total_num_tokens:593761 - perf/time_per_step:14.409698112999877 - perf/throughput:5150.706449085248
```

With a final result such as: 

```bash
(TaskRunner pid=87752) ("Final validation metrics: {'val-aux/openai/gsm8k/reward/mean@1': "
(TaskRunner pid=87752)  "0.4746019711902957, 'val-core/openai/gsm8k/acc/mean@1': 0.4746019711902957, "
(TaskRunner pid=87752)  "'val-aux/num_turns/min': 2, 'val-aux/num_turns/max': 2, "
(TaskRunner pid=87752)  "'val-aux/num_turns/mean': 2.0}")
``` 

Showing our models accuracy on the validation dataset after training. 