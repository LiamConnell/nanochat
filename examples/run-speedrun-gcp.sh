#!/bin/bash
# run-speedrun-gcp.sh - Launch nanochat speedrun on GCP with auto-shutdown

set -e

# Configuration - EDIT THESE
PROJECT_ID="${GCP_PROJECT_ID:-my-gcp-project}"
BUCKET_NAME="${GCS_BUCKET:-my-nanochat-models}"
ZONE="${GCP_ZONE:-us-central1-a}"
INSTANCE_NAME="nanochat-speedrun-$(date +%s)"

# Optional: Use spot instance for 70% cost savings (but can be preempted)
USE_SPOT="${USE_SPOT:-false}"

echo "========================================"
echo "Launching nanochat speedrun on GCP"
echo "========================================"
echo "Project: $PROJECT_ID"
echo "Bucket: gs://$BUCKET_NAME"
echo "Zone: $ZONE"
echo "Instance: $INSTANCE_NAME"
echo "Spot instance: $USE_SPOT"
echo ""

# 1. Verify gcloud is configured
if ! gcloud projects describe $PROJECT_ID &>/dev/null; then
    echo "Error: Project $PROJECT_ID not found or not accessible."
    echo "Please set GCP_PROJECT_ID environment variable or edit this script."
    exit 1
fi

# 2. Create GCS bucket if it doesn't exist
echo "Creating GCS bucket (if needed)..."
gsutil mb -l us-central1 gs://$BUCKET_NAME 2>/dev/null || true

# 3. Create startup script with configured bucket name
echo "Preparing startup script..."
STARTUP_SCRIPT=$(cat <<'EOF'
#!/bin/bash
set -e

# Configuration
BUCKET_NAME="BUCKET_NAME_PLACEHOLDER"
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

# Create a summary file
cat > /tmp/run_summary.txt <<SUMMARY
Nanochat Speedrun Complete
==========================
Run: $RUN_NAME
Completed: $(date)
Duration: ~4 hours

GCS Location: gs://$BUCKET_NAME/runs/$RUN_NAME/

Download with:
  gsutil -m cp -r gs://$BUCKET_NAME/runs/$RUN_NAME/ ./local-models/

View report:
  gsutil cat gs://$BUCKET_NAME/runs/$RUN_NAME/report.md
SUMMARY

gsutil cp /tmp/run_summary.txt gs://$BUCKET_NAME/runs/$RUN_NAME/summary.txt
cat /tmp/run_summary.txt

# Shutdown the instance (prevents runaway costs!)
echo "========================================"
echo "Shutting down instance in 60 seconds..."
echo "This prevents runaway costs."
echo "========================================"
sleep 60
sudo shutdown -h now
EOF
)

# Replace bucket name placeholder
STARTUP_SCRIPT="${STARTUP_SCRIPT//BUCKET_NAME_PLACEHOLDER/$BUCKET_NAME}"
echo "$STARTUP_SCRIPT" > /tmp/startup-script-configured.sh

# 4. Build gcloud command
GCLOUD_CMD="gcloud compute instances create $INSTANCE_NAME \
    --project=$PROJECT_ID \
    --zone=$ZONE \
    --machine-type=a3-highgpu-8g \
    --accelerator=type=nvidia-h100-80gb,count=8 \
    --maintenance-policy=TERMINATE \
    --service-account=default \
    --scopes=https://www.googleapis.com/auth/cloud-platform \
    --boot-disk-size=200GB \
    --boot-disk-type=pd-balanced \
    --image-family=deep-learning-platform-release \
    --image-project=ml-images \
    --metadata-from-file=startup-script=/tmp/startup-script-configured.sh \
    --metadata=google-logging-enabled=true,install-nvidia-driver=True"

# Add spot instance flags if requested
if [ "$USE_SPOT" = "true" ]; then
    GCLOUD_CMD="$GCLOUD_CMD --provisioning-model=SPOT --instance-termination-action=STOP --max-run-duration=14400s"
else
    GCLOUD_CMD="$GCLOUD_CMD --provisioning-model=STANDARD"
fi

# 5. Create and start VM
echo "Creating VM instance (this may take a minute)..."
eval $GCLOUD_CMD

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
echo "  gcloud compute ssh $INSTANCE_NAME --zone=$ZONE --project=$PROJECT_ID"
echo "  tail -f /var/log/nanochat-startup.log"
echo ""
echo "Or from your local machine:"
echo "  gcloud compute instances get-serial-port-output $INSTANCE_NAME --zone=$ZONE --project=$PROJECT_ID --port=1"
echo ""
echo "When complete, retrieve results:"
echo "  gsutil ls gs://$BUCKET_NAME/runs/"
echo "  gsutil cat gs://$BUCKET_NAME/runs/speedrun-*/report.md"
echo ""
echo "The VM will automatically shutdown when training completes."
echo "========================================"
