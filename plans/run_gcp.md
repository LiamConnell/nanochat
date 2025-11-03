# Running nanochat speedrun.sh on GCP with Auto-Shutdown

This guide shows how to run the nanochat speedrun (~$100, 4 hours) on GCP with automatic shutdown and weight persistence.

## Overview

The strategy is to:
1. Create a GPU VM with a startup script that runs training
2. Configure the VM to auto-shutdown when training completes
3. Save model weights to Google Cloud Storage (GCS) for later retrieval
4. Use preemptible/spot instances to save costs

## Prerequisites

- GCP account with billing enabled
- `gcloud` CLI installed and configured (`gcloud init`)
- A GCS bucket for storing model weights

## Option 1: Quick Setup (Recommended)

### Step 1: Create a GCS Bucket

```bash
# Create bucket for model storage
gsutil mb -l us-central1 gs://your-nanochat-models

# Or use an existing bucket
BUCKET_NAME="your-nanochat-models"
```

### Step 2: Create Startup Script

Save this as `startup-script.sh`:

```bash
#!/bin/bash
set -e

# Configuration
BUCKET_NAME="your-nanochat-models"
RUN_NAME="speedrun-$(date +%Y%m%d-%H%M%S)"

# Logging - redirect all output to log file and console
exec > >(tee -a /var/log/nanochat-startup.log)
exec 2>&1

echo "========================================"
echo "Starting nanochat speedrun at $(date)"
echo "Run name: $RUN_NAME"
echo "========================================"

# Install dependencies
echo "Installing system dependencies..."
apt-get update
apt-get install -y git curl build-essential unzip

# Install Rust (required for rustbpe tokenizer)
echo "Installing Rust..."
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

# Install uv (Python package manager)
echo "Installing uv..."
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.cargo/bin:$PATH"

# Clone nanochat repo
echo "Cloning nanochat repository..."
cd /root
git clone https://github.com/karpathy/nanochat.git
cd nanochat

# Set cache directory to use local disk (faster than network storage)
export NANOCHAT_BASE_DIR="/root/.cache/nanochat"
mkdir -p $NANOCHAT_BASE_DIR

# Optional: Set wandb run name (or use dummy for no wandb logging)
export WANDB_RUN=$RUN_NAME
# If you want to use wandb, first set your API key:
# export WANDB_API_KEY="your-wandb-api-key"
# Otherwise, speedrun.sh will use dummy mode (no wandb logging)

# Run the speedrun!
echo "========================================"
echo "Starting speedrun.sh (~4 hours)..."
echo "This will:"
echo "  1. Train tokenizer"
echo "  2. Pretrain base model (d20, 561M params)"
echo "  3. Midtrain on conversations and tasks"
echo "  4. Supervised fine-tuning (SFT)"
echo "========================================"

# Run speedrun in a screen session so we can monitor it
# (though it will complete automatically)
bash speedrun.sh

echo "========================================"
echo "Training complete at $(date)"
echo "========================================"

# Upload all model checkpoints and outputs to GCS
echo "Uploading results to GCS..."

# Upload all checkpoints (base, mid, sft)
if [ -d "$NANOCHAT_BASE_DIR/base_checkpoints" ]; then
    echo "Uploading base checkpoints..."
    gsutil -m cp -r $NANOCHAT_BASE_DIR/base_checkpoints gs://$BUCKET_NAME/runs/$RUN_NAME/
fi

if [ -d "$NANOCHAT_BASE_DIR/mid_checkpoints" ]; then
    echo "Uploading mid checkpoints..."
    gsutil -m cp -r $NANOCHAT_BASE_DIR/mid_checkpoints gs://$BUCKET_NAME/runs/$RUN_NAME/
fi

if [ -d "$NANOCHAT_BASE_DIR/chatsft_checkpoints" ]; then
    echo "Uploading SFT checkpoints..."
    gsutil -m cp -r $NANOCHAT_BASE_DIR/chatsft_checkpoints gs://$BUCKET_NAME/runs/$RUN_NAME/
fi

# Upload tokenizer
if [ -d "$NANOCHAT_BASE_DIR/tokenizer" ]; then
    echo "Uploading tokenizer..."
    gsutil -m cp -r $NANOCHAT_BASE_DIR/tokenizer gs://$BUCKET_NAME/runs/$RUN_NAME/
fi

# Upload report.md (the final report card)
if [ -f "report.md" ]; then
    echo "Uploading report.md..."
    gsutil cp report.md gs://$BUCKET_NAME/runs/$RUN_NAME/
fi

# Upload training log
gsutil cp /var/log/nanochat-startup.log gs://$BUCKET_NAME/runs/$RUN_NAME/training.log

echo "========================================"
echo "Upload complete!"
echo "Model saved to: gs://$BUCKET_NAME/runs/$RUN_NAME/"
echo "========================================"

# Create a summary file with URLs and info
cat > /tmp/run_summary.txt <<EOF
Nanochat Speedrun Complete
==========================
Run: $RUN_NAME
Started: $(head -1 /var/log/nanochat-startup.log | grep -oP '\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}' || echo 'N/A')
Completed: $(date)
Duration: ~4 hours

GCS Location: gs://$BUCKET_NAME/runs/$RUN_NAME/

Download with:
  gsutil -m cp -r gs://$BUCKET_NAME/runs/$RUN_NAME/ ./local-models/

View report:
  gsutil cat gs://$BUCKET_NAME/runs/$RUN_NAME/report.md
EOF

gsutil cp /tmp/run_summary.txt gs://$BUCKET_NAME/runs/$RUN_NAME/summary.txt
cat /tmp/run_summary.txt

# Shutdown the instance (prevents runaway costs!)
echo "========================================"
echo "Shutting down instance in 60 seconds..."
echo "This prevents runaway costs."
echo "========================================"
sleep 60
sudo shutdown -h now
```

### Step 3: Create the VM

```bash
# Set variables
PROJECT_ID="your-gcp-project"
ZONE="us-central1-a"  # Choose zone with GPU availability
INSTANCE_NAME="nanochat-speedrun-$(date +%s)"
BUCKET_NAME="your-nanochat-models"

# Create VM with 8x NVIDIA H100 GPUs (for full speedrun)
gcloud compute instances create $INSTANCE_NAME \
    --project=$PROJECT_ID \
    --zone=$ZONE \
    --machine-type=a3-highgpu-8g \
    --accelerator=type=nvidia-h100-80gb,count=8 \
    --maintenance-policy=TERMINATE \
    --provisioning-model=STANDARD \
    --service-account=default \
    --scopes=https://www.googleapis.com/auth/cloud-platform \
    --boot-disk-size=200GB \
    --boot-disk-type=pd-balanced \
    --image-family=deep-learning-platform-release \
    --image-project=ml-images \
    --metadata-from-file=startup-script=startup-script.sh \
    --metadata=google-logging-enabled=true,install-nvidia-driver=True

echo "VM created: $INSTANCE_NAME"
echo "Training will take approximately 4 hours."
echo ""
echo "Monitor progress with:"
echo "  gcloud compute ssh $INSTANCE_NAME --zone=$ZONE"
echo "  tail -f /var/log/nanochat-startup.log"
echo ""
echo "Or view serial console output:"
echo "  gcloud compute instances get-serial-port-output $INSTANCE_NAME --zone=$ZONE"
echo ""
echo "The VM will:"
echo "  1. Install dependencies and clone nanochat"
echo "  2. Run speedrun.sh (tokenizer → base → mid → SFT)"
echo "  3. Upload all checkpoints to gs://$BUCKET_NAME/runs/"
echo "  4. Automatically shutdown to prevent costs"
```

### Step 4: Monitor Progress

```bash
# View startup script logs
gcloud compute instances get-serial-port-output $INSTANCE_NAME --zone=$ZONE

# SSH into the instance (while it's running)
gcloud compute ssh $INSTANCE_NAME --zone=$ZONE

# Once inside, tail the logs
tail -f /var/log/nanochat-startup.log

# Check training progress
cat ~/nanochat/report.md
```

### Step 5: Retrieve Model Weights

After the instance shuts down (approximately 4 hours):

```bash
# List completed runs
gsutil ls gs://$BUCKET_NAME/runs/

# View the run summary
RUN_NAME="speedrun-20250101-120000"  # Use your actual run name
gsutil cat gs://$BUCKET_NAME/runs/$RUN_NAME/summary.txt

# View the report card (metrics and eval results)
gsutil cat gs://$BUCKET_NAME/runs/$RUN_NAME/report.md

# Download everything from a specific run
gsutil -m cp -r gs://$BUCKET_NAME/runs/$RUN_NAME/ ./local-models/$RUN_NAME/

# Or download specific checkpoints:
# Just the final SFT model (chat model)
gsutil -m cp -r gs://$BUCKET_NAME/runs/$RUN_NAME/chatsft_checkpoints/ ./models/sft/

# Just the base model (pretrained)
gsutil -m cp -r gs://$BUCKET_NAME/runs/$RUN_NAME/base_checkpoints/ ./models/base/

# Just the tokenizer
gsutil -m cp -r gs://$BUCKET_NAME/runs/$RUN_NAME/tokenizer/ ./models/tokenizer/
```

## Option 2: Using Spot/Preemptible Instances (Cost Savings)

Spot instances are ~70% cheaper but can be preempted. **Note:** For a 4-hour run, the risk of preemption is moderate. Consider using standard provisioning for important runs.

```bash
# Add these flags to the gcloud create command:
gcloud compute instances create $INSTANCE_NAME \
    --provisioning-model=SPOT \
    --instance-termination-action=STOP \
    --max-run-duration=14400s \  # 4 hours max
    # ... other flags ...
```

**Important considerations:**
- Spot instances can be preempted at any time
- The speedrun.sh script saves checkpoints at various stages (after tokenizer, base, mid, sft)
- If preempted, you'll need to manually resume from the last checkpoint
- For critical runs, use standard provisioning to guarantee completion

## Option 3: Using Vertex AI Training

For fully managed training with automatic resource cleanup:

```bash
# Create a training job that runs speedrun.sh
gcloud ai custom-jobs create \
    --region=us-central1 \
    --display-name=nanochat-speedrun-$(date +%s) \
    --worker-pool-spec=machine-type=a3-highgpu-8g,replica-count=1,accelerator-type=NVIDIA_H100_80GB,accelerator-count=8,container-image-uri=gcr.io/deeplearning-platform-release/pytorch-gpu.2-0:latest \
    --args="bash,-c,./startup-script.sh"

# Vertex AI handles:
# - VM provisioning
# - GPU setup
# - Automatic cleanup after completion
# - Built-in logging
```

Note: Requires adapting the startup script for containerized execution.

## GPU Availability and Machine Types

### Recommended Configurations

**For full speedrun (~$100, 4 hours):**
- Machine: `a3-highgpu-8g` (8x H100 80GB)
- Zone: `us-central1-a`, `us-east4-a`, `europe-west4-a`
- Cost: ~$24/hour × 4 hours = $96
- **This is the recommended configuration for speedrun.sh**

**For budget speedrun (8x longer):**
- Machine: `a2-highgpu-1g` (1x A100 40GB)
- Zone: `us-central1-a`, `us-west1-b`
- Cost: ~$3/hour × 32 hours = $96
- Note: Training will take 8x longer but same total cost
- To run on single GPU: omit `torchrun` in scripts (speedrun.sh handles this)

**For testing/development:**
- Machine: `n1-standard-8` + 1x V100
- Zone: Most zones
- Cost: ~$2.50/hour
- Use `dev/runcpu.sh` as reference for smaller configs
- Not suitable for full speedrun (would take days)

### Check GPU Availability

```bash
# List available GPU types in each zone
gcloud compute accelerator-types list

# Check quota
gcloud compute project-info describe --project=$PROJECT_ID
```

## Cost Optimization Tips

1. **Use Spot Instances**: 60-70% cheaper, good for fault-tolerant workloads
   ```bash
   --provisioning-model=SPOT
   ```

2. **Set Maximum Duration**: Prevent runaway costs
   ```bash
   --max-run-duration=14400s  # 4 hours
   ```

3. **Use Smaller GPUs for Development**: Test with V100 or T4 first
   ```bash
   --accelerator=type=nvidia-tesla-v100,count=1
   ```

4. **Delete Boot Disk After Shutdown**: Save storage costs
   ```bash
   --delete-disks=boot
   ```

5. **Use Prebuilt Docker Image**: Skip setup time (saves $$)
   - Build image once, reuse for multiple runs

6. **Committed Use Discounts**: If training regularly, commit to 1-3 year terms for 37-55% discount

## Automatic Cleanup Script

Create `cleanup.sh` to remove old instances:

```bash
#!/bin/bash
# Delete stopped instances older than 1 day

INSTANCES=$(gcloud compute instances list \
    --filter="name~'nanochat-training-' AND status=TERMINATED" \
    --format="value(name,zone)")

while IFS= read -r line; do
    NAME=$(echo $line | awk '{print $1}')
    ZONE=$(echo $line | awk '{print $2}')
    echo "Deleting instance: $NAME in $ZONE"
    gcloud compute instances delete $NAME --zone=$ZONE --quiet
done <<< "$INSTANCES"
```

Run as a cron job:
```bash
# Add to Cloud Scheduler
gcloud scheduler jobs create http cleanup-old-instances \
    --schedule="0 2 * * *" \
    --uri="https://cloudscheduler.googleapis.com/v1/projects/$PROJECT_ID/locations/us-central1/jobs/cleanup-old-instances:run" \
    --http-method=POST
```

## Monitoring and Alerts

### Set Up Budget Alerts

```bash
# Create budget alert at $200
gcloud billing budgets create \
    --billing-account=BILLING_ACCOUNT_ID \
    --display-name="Nanochat Training Budget" \
    --budget-amount=200 \
    --threshold-rule=percent=50 \
    --threshold-rule=percent=90 \
    --threshold-rule=percent=100
```

### Monitor Training with Cloud Logging

```bash
# View real-time logs
gcloud logging read "resource.type=gce_instance AND resource.labels.instance_id=$INSTANCE_ID" \
    --limit=50 \
    --format=json

# Set up log-based metric for training completion
gcloud logging metrics create training_complete \
    --description="Training completion events" \
    --log-filter='textPayload=~"Training complete"'
```

## Troubleshooting

### Instance Won't Start

```bash
# Check errors
gcloud compute operations list \
    --filter="targetLink:$INSTANCE_NAME" \
    --limit=1

# Common issues:
# - GPU quota exceeded: Request quota increase
# - Zone out of capacity: Try different zone
# - Billing not enabled: Enable billing
```

### Training Fails

```bash
# SSH in and check logs
gcloud compute ssh $INSTANCE_NAME --zone=$ZONE
tail -f /var/log/nanochat-startup.log

# Common issues:
# - OOM: Reduce --device_batch_size
# - CUDA error: Check driver installation
# - Timeout: Increase --max-run-duration
```

### Weights Not Uploaded

```bash
# Check if bucket exists
gsutil ls gs://$BUCKET_NAME/

# Check VM service account permissions
gcloud projects get-iam-policy $PROJECT_ID \
    --flatten="bindings[].members" \
    --filter="bindings.members:serviceAccount:"

# Grant storage permissions if needed
PROJECT_NUMBER=$(gcloud projects describe $PROJECT_ID --format="value(projectNumber)")
SERVICE_ACCOUNT="$PROJECT_NUMBER-compute@developer.gserviceaccount.com"

gcloud projects add-iam-policy-binding $PROJECT_ID \
    --member="serviceAccount:$SERVICE_ACCOUNT" \
    --role="roles/storage.objectAdmin"
```

## Complete Example: End-to-End Run

Save this as `run-speedrun-gcp.sh`:

```bash
#!/bin/bash
# run-speedrun-gcp.sh - Launch nanochat speedrun on GCP with auto-shutdown

set -e

# Configuration - EDIT THESE
PROJECT_ID="my-gcp-project"
BUCKET_NAME="my-nanochat-models"
ZONE="us-central1-a"  # Choose zone with H100 availability
INSTANCE_NAME="nanochat-speedrun-$(date +%s)"

echo "========================================"
echo "Launching nanochat speedrun on GCP"
echo "========================================"
echo "Project: $PROJECT_ID"
echo "Bucket: gs://$BUCKET_NAME"
echo "Zone: $ZONE"
echo "Instance: $INSTANCE_NAME"
echo ""

# 1. Create GCS bucket if it doesn't exist
echo "Creating GCS bucket (if needed)..."
gsutil mb -l us-central1 gs://$BUCKET_NAME 2>/dev/null || true

# 2. Update startup script with your bucket name
echo "Preparing startup script..."
sed "s/your-nanochat-models/$BUCKET_NAME/g" startup-script.sh > /tmp/startup-script-configured.sh

# 3. Create and start VM with 8x H100 GPUs
echo "Creating VM instance (this may take a minute)..."
gcloud compute instances create $INSTANCE_NAME \
    --project=$PROJECT_ID \
    --zone=$ZONE \
    --machine-type=a3-highgpu-8g \
    --accelerator=type=nvidia-h100-80gb,count=8 \
    --maintenance-policy=TERMINATE \
    --provisioning-model=STANDARD \
    --service-account=default \
    --scopes=https://www.googleapis.com/auth/cloud-platform \
    --boot-disk-size=200GB \
    --boot-disk-type=pd-balanced \
    --image-family=deep-learning-platform-release \
    --image-project=ml-images \
    --metadata-from-file=startup-script=/tmp/startup-script-configured.sh \
    --metadata=google-logging-enabled=true,install-nvidia-driver=True

echo ""
echo "========================================"
echo "VM Created Successfully!"
echo "========================================"
echo ""
echo "Instance: $INSTANCE_NAME"
echo "Zone: $ZONE"
echo "Training duration: ~4 hours"
echo "Estimated cost: ~\$96"
echo ""
echo "Monitor progress:"
echo "  gcloud compute ssh $INSTANCE_NAME --zone=$ZONE"
echo "  tail -f /var/log/nanochat-startup.log"
echo ""
echo "Or from your local machine:"
echo "  gcloud compute instances get-serial-port-output $INSTANCE_NAME --zone=$ZONE --port=1"
echo ""
echo "When complete, retrieve results:"
echo "  gsutil ls gs://$BUCKET_NAME/runs/"
echo "  gsutil cat gs://$BUCKET_NAME/runs/speedrun-*/report.md"
echo ""
echo "The VM will automatically shutdown when training completes."
echo "========================================"
```

Then run:

```bash
chmod +x run-speedrun-gcp.sh
./run-speedrun-gcp.sh
```

## Summary

**Pros of this approach:**
- ✅ Fully automated - no manual intervention needed
- ✅ Auto-shutdown prevents runaway costs
- ✅ All checkpoints (tokenizer, base, mid, SFT) persisted to GCS
- ✅ Training log and report.md automatically uploaded
- ✅ Works with any GPU configuration (scales automatically)
- ✅ Can monitor progress remotely or let it run unattended

**Estimated costs:**
- **Speedrun (8x H100, 4 hours)**: ~$96 (recommended)
- **Budget speedrun (1x A100, 32 hours)**: ~$96 (same cost, 8x slower)
- **Storage (50GB weights, 1 month)**: ~$1
- **Total for complete run**: ~$97

**What you get:**
- Trained tokenizer (vocab size 65,536)
- Base model checkpoint (d20, 561M params)
- Midtrained model (conversation-aware)
- SFT model (chat-ready)
- Full report.md with metrics and evaluations
- All training logs

**Timeline:**
1. VM creation: ~2 minutes
2. Dependency installation: ~5 minutes
3. Speedrun execution: ~4 hours
4. Upload to GCS: ~5 minutes
5. VM shutdown: automatic

**Next steps:**
1. Copy `startup-script.sh` from this guide
2. Edit bucket name in the script
3. Run `run-speedrun-gcp.sh` (or create VM manually)
4. Wait ~4 hours
5. Download checkpoints from GCS
6. Chat with your model!

**Pro tip:** Set up budget alerts at $50, $90, and $100 to prevent surprises.

---

# Inference Deployment

Once you've trained your model, you can deploy it for inference on much cheaper hardware. The d20 model (561M params) is small enough to run on CPU or a single small GPU.

## Memory Requirements

For inference with the d20 model (561M params):

**Model weights:**
- FP32: ~2.2GB (561M × 4 bytes)
- BF16: ~1.1GB (561M × 2 bytes)
- INT8: ~560MB (561M × 1 byte, quantized)

**Runtime memory (includes KV cache for context):**
- Minimum: ~3GB RAM (model + small batch)
- Recommended: ~8GB RAM (model + KV cache for longer contexts)
- With GPU: ~4GB VRAM (BF16 model + KV cache)

**CPU is totally viable** for single-user inference with this model size!

## Option 1: Cloud Run (Serverless, Auto-scaling)

Cloud Run can work for CPU inference, but has limitations:
- ✅ Automatically scales to zero (no cost when idle)
- ✅ No server management
- ❌ **No GPU support** (CPU only)
- ❌ 4GB memory limit (can be tight with KV cache)
- ❌ Cold start latency (5-10 seconds)
- ❌ 60 second request timeout (not great for long generations)

**Verdict:** Cloud Run works for small demos but isn't ideal for production inference due to memory limits and no GPU.

## Option 2: Small GPU VM (Recommended)

A small GPU VM is much cheaper than training and provides good performance:

```bash
# Create inference VM with 1x T4 GPU (smallest/cheapest)
gcloud compute instances create nanochat-inference \
    --zone=us-central1-a \
    --machine-type=n1-standard-4 \
    --accelerator=type=nvidia-tesla-t4,count=1 \
    --maintenance-policy=TERMINATE \
    --scopes=https://www.googleapis.com/auth/cloud-platform \
    --boot-disk-size=50GB \
    --image-family=deep-learning-platform-release \
    --image-project=ml-images \
    --metadata=install-nvidia-driver=True

# Cost: ~$0.35/hour (T4) + ~$0.19/hour (n1-standard-4) = ~$0.54/hour
# Or ~$13/day if running 24/7
```

**Setup inference server:**

```bash
# SSH into instance
gcloud compute ssh nanochat-inference --zone=us-central1-a

# Download your trained model from GCS
gsutil -m cp -r gs://your-bucket/runs/speedrun-*/chatsft_checkpoints/ ./models/
gsutil -m cp -r gs://your-bucket/runs/speedrun-*/tokenizer/ ./models/

# Clone nanochat repo
git clone https://github.com/karpathy/nanochat.git
cd nanochat

# Set up environment
uv venv
source .venv/bin/activate
uv sync --extra gpu

# Point to your downloaded model
export NANOCHAT_BASE_DIR="/home/$USER/models"

# Run web server
python -m scripts.chat_web
```

Access at `http://[EXTERNAL_IP]:8000`

**Pro tips:**
- Use a static IP to avoid IP changes: `gcloud compute addresses create nanochat-ip --region=us-central1`
- Stop VM when not in use: `gcloud compute instances stop nanochat-inference --zone=us-central1-a`
- Start only when needed: `gcloud compute instances start nanochat-inference --zone=us-central1-a`

## Option 3: CPU-Only VM (Ultra Cheap)

For development or low-traffic use, CPU inference is perfectly fine:

```bash
# Create CPU-only inference VM
gcloud compute instances create nanochat-inference-cpu \
    --zone=us-central1-a \
    --machine-type=n2-standard-4 \
    --scopes=https://www.googleapis.com/auth/cloud-platform \
    --boot-disk-size=50GB \
    --image-family=ubuntu-2004-lts \
    --image-project=ubuntu-os-cloud

# Cost: ~$0.19/hour = ~$4.50/day
```

**Performance expectations (d20 model on n2-standard-4):**
- Inference speed: ~5-10 tokens/second
- Cold start: <1 second
- Good for: Single user, interactive chat, demos

## Option 4: Vertex AI Prediction (Managed)

For production workloads, Vertex AI provides managed serving:

```bash
# Upload model to Vertex AI Model Registry
gcloud ai models upload \
    --region=us-central1 \
    --display-name=nanochat-d20 \
    --container-image-uri=gcr.io/your-project/nanochat-serve:latest \
    --artifact-uri=gs://your-bucket/runs/speedrun-*/chatsft_checkpoints/

# Deploy to endpoint with auto-scaling
gcloud ai endpoints create \
    --region=us-central1 \
    --display-name=nanochat-endpoint

gcloud ai endpoints deploy-model $ENDPOINT_ID \
    --region=us-central1 \
    --model=$MODEL_ID \
    --machine-type=n1-standard-4 \
    --accelerator=type=nvidia-tesla-t4,count=1 \
    --min-replica-count=0 \
    --max-replica-count=3
```

**Features:**
- Auto-scaling (scales to 0 when idle)
- Load balancing
- Monitoring and logging
- ~$0.54/hour when active + small serving fee

## Option 5: Cloud Run with CPU (For Light Use)

If you want to try Cloud Run despite limitations, here's how:

**Create `Dockerfile`:**

```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install uv and dependencies
RUN pip install uv
COPY . /app
RUN uv pip install --system torch --index-url https://download.pytorch.org/whl/cpu
RUN uv pip install --system -r requirements.txt

# Download model weights (baked into container)
# Or download at runtime from GCS
ARG MODEL_PATH
COPY $MODEL_PATH /app/models/

# Run web server
ENV PORT=8080
CMD python -m scripts.chat_web --port=$PORT
```

**Deploy:**

```bash
# Build and push container
gcloud builds submit --tag gcr.io/your-project/nanochat-serve

# Deploy to Cloud Run (CPU, 4GB memory max)
gcloud run deploy nanochat \
    --image gcr.io/your-project/nanochat-serve \
    --platform managed \
    --region us-central1 \
    --memory 4Gi \
    --cpu 2 \
    --timeout 300 \
    --allow-unauthenticated

# Cost: $0.00002400/vCPU-second + $0.00000250/GiB-second
# Roughly $0.10-0.50 per hour of actual usage
# Scales to zero when idle!
```

**Limitations:**
- 4GB memory limit (might OOM with long conversations due to KV cache)
- CPU only (slow inference, ~2-3 tokens/sec)
- 300 second timeout (can't generate very long responses)
- Cold starts (~10 seconds)

**Best for:** Demos, very light usage, proof-of-concepts

## Recommendation by Use Case

| Use Case | Recommended Setup | Cost | Setup Complexity |
|----------|------------------|------|------------------|
| **Development/Testing** | CPU-only VM (n2-standard-4) | ~$5/day | Low |
| **Personal/Low-traffic** | T4 GPU VM (stop when not in use) | ~$0.50/hour | Low |
| **Demo/Proof-of-concept** | Cloud Run (CPU) | ~$0.50/hour active | Medium |
| **Production (low-traffic)** | Small GPU VM (always on) | ~$13/day | Low |
| **Production (variable traffic)** | Vertex AI with auto-scaling | Variable | High |

## Cost Comparison (30-day month)

**Training (one-time):**
- Speedrun: ~$96

**Inference (ongoing):**
- Cloud Run (1 hour/day active): ~$15/month
- T4 VM (4 hours/day): ~$65/month
- T4 VM (24/7): ~$390/month
- CPU VM (24/7): ~$135/month
- Vertex AI (4 hours/day avg): ~$70/month

## Example: Minimal Inference Setup

Here's the absolute cheapest way to run inference:

```bash
# 1. Create smallest CPU VM
gcloud compute instances create nanochat-micro \
    --zone=us-central1-a \
    --machine-type=e2-medium \
    --boot-disk-size=20GB \
    --scopes=cloud-platform

# Cost: ~$0.03/hour = ~$0.70/day

# 2. SSH and setup
gcloud compute ssh nanochat-micro --zone=us-central1-a

# 3. Download model and run
git clone https://github.com/karpathy/nanochat.git
cd nanochat
uv venv && source .venv/bin/activate
uv sync --extra cpu
gsutil cp -r gs://your-bucket/runs/speedrun-*/chatsft_checkpoints/ ./models/
python -m scripts.chat_cli

# Performance: ~2-5 tokens/sec (perfectly usable for single user!)
```

## Key Takeaways

1. **You don't need a GPU** for inference with the d20 model (561M params)
2. **CPU inference is viable** for single-user, interactive chat (~2-5 tok/sec)
3. **A small T4 GPU** gives much better performance at ~$0.50/hour
4. **Cloud Run works** but has memory/timeout constraints
5. **Stop VMs when not in use** to save money (trivial to restart)
6. **Training is expensive, inference is cheap** (~$96 to train, ~$5-13/day to serve)

The d20 model is deliberately designed to be small enough for inference on modest hardware!
