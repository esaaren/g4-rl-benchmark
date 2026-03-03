This quick guide will walk you through running NeMo RL on a single G4 (RTX PRO 6000) VM on GCP.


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

# 5. Run a nemorl container 

```bash
sudo docker run --runtime=nvidia --gpus all \
    --net=host \
    --shm-size="10g" \
    --cap-add=SYS_ADMIN \
    --rm -it \
    --entrypoint /bin/bash \
    nvcr.io/nvidia/nemo-rl:v0.5.0
```

# 6. Pre-process the dataset so it works with our GRPO example 

```bash
sed -i 's/subset: Optional\[str\] = None/subset: Optional[str] = "main"/' /opt/nemo-rl/nemo_rl/data/datasets/response_datasets/response_dataset.py
sed -i 's/raw_dataset = load_dataset(data_path)/raw_dataset = load_dataset(data_path, "main")/' /opt/nemo-rl/nemo_rl/data/datasets/utils.py
```

# 7. Run GRPO for Gemma3-1b 
```bash
uv run python examples/run_grpo_math.py \
  --config examples/configs/recipes/llm/grpo-gemma3-1b-it-1n8g-fsdp2tp1.yaml \
  cluster.num_nodes=1 \
  cluster.gpus_per_node=8 \
  grpo.max_num_steps=10 \
  data.dataset_name=ResponseDataset \
  +data.train_data_path=openai/gsm8k \
  +data.val_data_path=openai/gsm8k \
  +data.val_split=test \
  +data.train_split=train \
  +data.subset="main" \
  +data.input_key="question" \
  +data.output_key="answer" \
  grpo.num_prompts_per_step=16 \
  grpo.num_generations_per_prompt=64 \
  logger.tensorboard_enabled=False \
  logger.wandb_enabled=False 
```

# 8. Results, should look similar to below, for each step
``` bash
========================= Step 3/10 =========================
▶ Preparing batch...
▶ Generating responses for batch of size 1024...
(VllmGenerationWorker pid=222303) INFO 03-03 17:31:36 [abstract.py:324] It took 0.005244 seconds to wake up tags ['kv_cache']. [repeated 7x across cluster]
(VllmGenerationWorker pid=222303) INFO 03-03 17:31:41 [block_pool.py:390] Successfully reset prefix cache [repeated 14x across cluster]
(VllmGenerationWorker pid=222299) INFO 03-03 17:32:00 [abstract.py:324] It took 0.078645 seconds to wake up tags ['weights'].
(VllmGenerationWorker pid=222303) INFO 03-03 17:31:41 [cumem.py:239] CuMemAllocator: sleep freed 47.42 GiB memory in total, of which 1.97 GiB is backed up in CPU and the rest 45.45 GiB is discarded directly. [repeated 7x across cluster]
(VllmGenerationWorker pid=222303) INFO 03-03 17:31:41 [gpu_worker.py:142] Sleep mode freed 48.06 GiB memory, 2.37 GiB memory is still in use. [repeated 7x across cluster]
(VllmGenerationWorker pid=222303) INFO 03-03 17:31:41 [abstract.py:306] It took 0.255147 seconds to fall asleep. [repeated 7x across cluster]
(VllmGenerationWorker pid=222300) INFO 03-03 17:32:00 [abstract.py:324] It took 0.079056 seconds to wake up tags ['weights'].
(DTensorPolicyWorkerV2[rank=0] pid=262416) DTensorPolicyWorkerV2[rank=0]: Packed 1 groups of tensors
(DTensorPolicyWorkerV2[rank=0] pid=262416) GPU Memory after optimizer offload: 0.02GB allocated, 0.04GB reserved
Adding requests: 100%|██████████| 128/128 [00:00<00:00, 26380.57it/s] [repeated 8x across cluster]
Processed prompts:   0%|          | 0/128 [00:00<?, ?it/s, est. speed input: 0.00 toks/s, output: 0.00 toks/s] [repeated 8x across cluster]
Processed prompts:  61%|██████    | 78/128 [00:02<00:01, 40.90it/s, est. speed input: 3339.61 toks/s, output: 7263.02 toks/s] [repeated 58x across cluster]
Processed prompts:  96%|█████████▌| 123/128 [00:01<00:00, 101.09it/s, est. speed input: 7711.91 toks/s, output: 13071.45 toks/s]
Processed prompts: 100%|██████████| 128/128 [00:01<00:00, 65.66it/s, est. speed input: 6435.63 toks/s, output: 10192.07 toks/s] 
Processed prompts: 100%|██████████| 128/128 [00:02<00:00, 52.16it/s, est. speed input: 5711.88 toks/s, output: 14809.47 toks/s] [repeated 3x across cluster]
Processed prompts: 100%|██████████| 128/128 [00:02<00:00, 48.37it/s, est. speed input: 4957.78 toks/s, output: 14539.27 toks/s]
Adding requests:   0%|          | 0/128 [00:00<?, ?it/s]
Adding requests: 100%|██████████| 128/128 [00:00<00:00, 25444.12it/s]
(VllmGenerationWorker pid=222304) 
Processed prompts:  70%|██████▉   | 89/128 [00:01<00:00, 125.12it/s, est. speed input: 5231.99 toks/s, output: 10917.26 toks/s]
Processed prompts: 100%|██████████| 128/128 [00:01<00:00, 70.50it/s, est. speed input: 6169.23 toks/s, output: 12972.93 toks/s] 
Processed prompts:  91%|█████████▏| 117/128 [00:02<00:00, 70.25it/s, est. speed input: 5299.46 toks/s, output: 12034.73 toks/s] 
(VllmGenerationWorker pid=222303) INFO 03-03 17:32:01 [abstract.py:324] It took 0.004455 seconds to wake up tags ['kv_cache']. [repeated 8x across cluster]
(VllmGenerationWorker pid=222300) INFO 03-03 17:32:06 [block_pool.py:390] Successfully reset prefix cache
(VllmGenerationWorker pid=222303) INFO 03-03 17:32:00 [abstract.py:324] It took 0.077926 seconds to wake up tags ['weights']. [repeated 6x across cluster]
(VllmGenerationWorker pid=222304) INFO 03-03 17:32:06 [block_pool.py:390] Successfully reset prefix cache
(VllmGenerationWorker pid=222305) INFO 03-03 17:32:06 [cumem.py:239] CuMemAllocator: sleep freed 47.42 GiB memory in total, of which 1.97 GiB is backed up in CPU and the rest 45.45 GiB is discarded directly.
(VllmGenerationWorker pid=222305) INFO 03-03 17:32:06 [gpu_worker.py:142] Sleep mode freed 48.08 GiB memory, 2.37 GiB memory is still in use.
(VllmGenerationWorker pid=222305) INFO 03-03 17:32:06 [abstract.py:306] It took 0.112920 seconds to fall asleep.
▶ Processing rewards...,
▶ Computing advantages...
▶ Preparing for logprob inference...
▶ Computing logprobs...
▶ Preparing for training...
▶ Training policy...
Logged data to logs/grpo-gemma3-1b-it-1n8g-fsdp2tp1/exp_005/train_data_step3.jsonl

📊 Training Results:
  • Loss: 0.0000
  • Generation KL Error: 0.0011
  • Avg Reward: 0.0000
  • Mean Generation Length: 237.3457

⏱️  Timing:
  • Total step time: 24.54s
  • policy_training: 12.35s (50.3%)
  • generation: 4.50s (18.3%)
  • policy_and_reference_logprobs: 3.68s (15.0%)
  • prepare_for_generation/total: 2.20s (9.0%)
  • logprob_inference_prep: 0.80s (3.3%)
  • prepare_for_generation/transfer_and_update_weights: 0.59s (2.4%)
  • data_processing: 0.50s (2.1%)
  • training_prep: 0.50s (2.0%)
  • reward_calculation: 0.01s (0.0%)

🔍 Performance Metrics:
  • Mean Total Tokens per Sample: 240.09
  • Throughputs (per GPU):
    - E2E (Samples/sec/gpu): 5.22
    - E2E (Tokens/sec/gpu): 1761.16
    - Policy Training (Tokens/sec/gpu): 3500.99
    - Policy and Reference Logprobs (Tokens/sec/gpu): 11735.64
    - Training Worker Group (Tokens/sec/gpu): 2696.55
    - Generation Worker Group (Tokens/sec/gpu): 9608.41
  • Throughputs (per Group):
    - E2E (Samples/sec): 41.73
    - E2E (Tokens/sec): 14089.25
    - Training Worker Group (Tokens/sec): 21572.39
    - Generation Worker Group (Tokens/sec): 76867.31
```