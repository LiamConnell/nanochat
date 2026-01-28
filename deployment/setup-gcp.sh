#!/bin/bash
# =============================================================================
# GCP Project Setup for nanochat Training
# =============================================================================
# This script initializes a GCP project with all required resources for
# nanochat training on Vertex AI.
#
# Usage:
#   ./setup-gcp.sh [OPTIONS]
#
# Options:
#   --help         Show this help message
#   --dry-run      Print commands without executing them
#   --project=ID   Set the GCP project ID (overrides GCP_PROJECT_ID)
#
# Prerequisites:
#   - gcloud CLI installed and authenticated
#   - Billing account linked or provided via GCP_BILLING_ACCOUNT
# =============================================================================

set -euo pipefail

# =============================================================================
# Help Function
# =============================================================================

show_help() {
    cat << 'EOF'
GCP Project Setup for nanochat Training

Usage:
  ./setup-gcp.sh [OPTIONS]

Options:
  --help         Show this help message and exit
  --dry-run      Print commands without executing them
  --project=ID   Set the GCP project ID (overrides GCP_PROJECT_ID env var)

Environment Variables:
  GCP_PROJECT_ID      Default project ID (default: nanochat-training)
  GCP_REGION          Default region (default: us-central1)
  GCP_ZONE            Default zone (default: us-central1-a)
  GCP_BILLING_ACCOUNT Billing account to link (auto-detected if not set)

Examples:
  # Run with defaults
  ./setup-gcp.sh

  # Preview what would happen
  ./setup-gcp.sh --dry-run

  # Use a specific project
  ./setup-gcp.sh --project=my-nanochat-project

  # Combine options
  ./setup-gcp.sh --project=my-project --dry-run
EOF
    exit 0
}

# =============================================================================
# Argument Parsing
# =============================================================================

DRY_RUN=false
PROJECT_ID_ARG=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --help|-h)
            show_help
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --project=*)
            PROJECT_ID_ARG="${1#*=}"
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# =============================================================================
# Dry-run wrapper function
# =============================================================================

run_cmd() {
    if [ "$DRY_RUN" = true ]; then
        echo "[DRY-RUN] $*"
    else
        "$@"
    fi
}

# Configuration (can be overridden via environment variables or --project flag)
if [ -n "$PROJECT_ID_ARG" ]; then
    PROJECT_ID="$PROJECT_ID_ARG"
else
    PROJECT_ID="${GCP_PROJECT_ID:-nanochat-training}"
fi
REGION="${GCP_REGION:-us-central1}"
ZONE="${GCP_ZONE:-us-central1-a}"
BILLING_ACCOUNT="${GCP_BILLING_ACCOUNT:-}"

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }
log_section() { echo -e "\n${BLUE}=== $1 ===${NC}"; }

if [ "$DRY_RUN" = true ]; then
    log_warn "Running in dry-run mode - commands will be printed but not executed"
fi

# =============================================================================
# Check Prerequisites
# =============================================================================

log_section "Checking Prerequisites"

command -v gcloud &> /dev/null || log_error "gcloud CLI not installed. Install from https://cloud.google.com/sdk/docs/install"
command -v gsutil &> /dev/null || log_error "gsutil not found. Should be installed with gcloud SDK"

# Check authentication
if ! gcloud auth list --filter=status:ACTIVE --format="value(account)" | head -1 &> /dev/null; then
    log_error "Not authenticated with gcloud. Run 'gcloud auth login' first."
fi

log_info "gcloud CLI is installed and authenticated"

# =============================================================================
# Project Setup
# =============================================================================

log_section "Project Setup"

# Check if project exists
if gcloud projects describe "$PROJECT_ID" &> /dev/null; then
    log_info "Using existing project: $PROJECT_ID"
else
    if [ -z "$BILLING_ACCOUNT" ]; then
        # Get default billing account
        BILLING_ACCOUNT=$(gcloud billing accounts list --format="value(name)" --limit=1)
        if [ -z "$BILLING_ACCOUNT" ]; then
            log_error "No billing account found. Set GCP_BILLING_ACCOUNT or link via console."
        fi
        log_info "Using billing account: $BILLING_ACCOUNT"
    fi
    log_info "Creating new project: $PROJECT_ID"
    run_cmd gcloud projects create "$PROJECT_ID"
    run_cmd gcloud billing projects link "$PROJECT_ID" --billing-account="$BILLING_ACCOUNT"
fi

# Set as active project
run_cmd gcloud config set project "$PROJECT_ID"
run_cmd gcloud config set compute/region "$REGION"
run_cmd gcloud config set compute/zone "$ZONE"

log_info "Project configured: $PROJECT_ID in $REGION"

# =============================================================================
# Enable Required APIs
# =============================================================================

log_section "Enabling Required APIs"

APIS=(
    "aiplatform.googleapis.com"           # Vertex AI
    "compute.googleapis.com"              # Compute Engine
    "storage.googleapis.com"              # Cloud Storage
    "artifactregistry.googleapis.com"     # Artifact Registry
    "cloudbuild.googleapis.com"           # Cloud Build
    "monitoring.googleapis.com"           # Cloud Monitoring
    "logging.googleapis.com"              # Cloud Logging
    "billingbudgets.googleapis.com"       # Budget alerts
    "generativelanguage.googleapis.com"   # Gemini API (for contextual distillation)
    "secretmanager.googleapis.com"        # Secret Manager (for API keys)
)

for api in "${APIS[@]}"; do
    log_info "Enabling $api..."
    run_cmd gcloud services enable "$api" --quiet
done

log_info "All required APIs enabled"

# =============================================================================
# Check GPU Quota
# =============================================================================

log_section "Checking GPU Quota"

check_gpu_quota() {
    local gpu_type=$1
    local metric_name=$2

    quota_info=$(gcloud compute regions describe "$REGION" \
        --format="json" 2>/dev/null | \
        python3 -c "
import sys, json
data = json.load(sys.stdin)
for q in data.get('quotas', []):
    if q.get('metric') == '$metric_name':
        print(f\"{q.get('limit', 0):.0f}|{q.get('usage', 0):.0f}\")
        break
" 2>/dev/null || echo "0|0")

    if [ -n "$quota_info" ]; then
        limit=$(echo "$quota_info" | cut -d'|' -f1)
        usage=$(echo "$quota_info" | cut -d'|' -f2)
        available=$((${limit%.*} - ${usage%.*}))

        if [ "$available" -lt 8 ]; then
            log_warn "$gpu_type: $available available (limit: $limit, used: $usage)"
            log_warn "  Request quota increase at: https://console.cloud.google.com/iam-admin/quotas?project=$PROJECT_ID"
            return 1
        else
            log_info "$gpu_type: $available available (limit: $limit, used: $usage)"
            return 0
        fi
    else
        log_warn "$gpu_type: Unable to check quota"
        return 1
    fi
}

# Check H100 quota (for speedrun/run1000)
check_gpu_quota "NVIDIA_H100_80GB" "NVIDIA_H100_80GB_GPUS" || true

# Check A100 quota (alternative)
check_gpu_quota "NVIDIA_A100_80GB" "NVIDIA_A100_80GB_GPUS" || true

echo ""
log_info "If you need more GPU quota, request at:"
log_info "  https://console.cloud.google.com/iam-admin/quotas?project=$PROJECT_ID"

# =============================================================================
# Service Accounts
# =============================================================================

log_section "Configuring Service Account"

SA_NAME="nanochat-training"
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

if gcloud iam service-accounts describe "$SA_EMAIL" &> /dev/null 2>&1; then
    log_info "Using existing service account: $SA_EMAIL"
else
    log_info "Creating service account: $SA_NAME"
    run_cmd gcloud iam service-accounts create "$SA_NAME" \
        --display-name="nanochat Training Service Account"
fi

# Grant required roles
log_info "Configuring IAM roles..."
ROLES=(
    "roles/aiplatform.user"               # Submit Vertex AI jobs
    "roles/storage.objectAdmin"           # Read/write GCS (scoped to nanochat buckets)
    "roles/artifactregistry.reader"       # Pull container images
    "roles/logging.logWriter"             # Write logs
    "roles/monitoring.metricWriter"       # Write metrics
    "roles/secretmanager.secretAccessor"  # Access secrets (for WandB API key)
)

for role in "${ROLES[@]}"; do
    run_cmd gcloud projects add-iam-policy-binding "$PROJECT_ID" \
        --member="serviceAccount:$SA_EMAIL" \
        --role="$role" \
        --quiet 2>/dev/null || true
done

log_info "Service account configured with required roles"

# =============================================================================
# Cloud Storage Buckets
# =============================================================================

log_section "Creating GCS Buckets"

# Get project number for globally unique bucket names
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format="value(projectNumber)" 2>/dev/null || echo "")
if [ -z "$PROJECT_NUMBER" ]; then
    if [ "$DRY_RUN" = true ]; then
        PROJECT_NUMBER="PROJECT_NUMBER"
        log_warn "Could not get project number (dry-run mode) - using placeholder"
    else
        log_error "Could not retrieve project number for $PROJECT_ID"
    fi
fi

BUCKET_PREFIX="gs://nanochat-${PROJECT_NUMBER}"

create_bucket_if_not_exists() {
    local bucket=$1
    local lifecycle_file=$2

    if gsutil ls "$bucket" &> /dev/null 2>&1; then
        log_info "Bucket exists: $bucket"
    else
        log_info "Creating bucket: $bucket"
        run_cmd gsutil mb -l "$REGION" "$bucket"
        if [ -n "$lifecycle_file" ]; then
            run_cmd gsutil lifecycle set "$lifecycle_file" "$bucket"
        fi
    fi
}

# Data bucket - for training datasets
DATA_BUCKET="${BUCKET_PREFIX}-data"
create_bucket_if_not_exists "$DATA_BUCKET" ""

# Checkpoints bucket - for model checkpoints (with nearline transition)
CHECKPOINT_BUCKET="${BUCKET_PREFIX}-checkpoints"
if ! gsutil ls "$CHECKPOINT_BUCKET" &> /dev/null 2>&1; then
    run_cmd gsutil mb -l "$REGION" "$CHECKPOINT_BUCKET"
    # Set nearline transition for old checkpoints
    if [ "$DRY_RUN" = true ]; then
        echo "[DRY-RUN] gsutil lifecycle set - $CHECKPOINT_BUCKET <<'LIFECYCLE_EOF'"
        echo '{"rule": [{"action": {"type": "SetStorageClass", "storageClass": "NEARLINE"}, "condition": {"age": 30}}]}'
        echo "LIFECYCLE_EOF"
    else
        gsutil lifecycle set - "$CHECKPOINT_BUCKET" <<'LIFECYCLE_EOF'
{
  "rule": [
    {"action": {"type": "SetStorageClass", "storageClass": "NEARLINE"}, "condition": {"age": 30}}
  ]
}
LIFECYCLE_EOF
    fi
    log_info "Created bucket with lifecycle policy: $CHECKPOINT_BUCKET"
else
    log_info "Bucket exists: $CHECKPOINT_BUCKET"
fi

# Artifacts bucket - for logs, reports, etc.
ARTIFACTS_BUCKET="${BUCKET_PREFIX}-artifacts"
if ! gsutil ls "$ARTIFACTS_BUCKET" &> /dev/null 2>&1; then
    run_cmd gsutil mb -l "$REGION" "$ARTIFACTS_BUCKET"
    # Auto-delete temp files after 90 days
    if [ "$DRY_RUN" = true ]; then
        echo "[DRY-RUN] gsutil lifecycle set - $ARTIFACTS_BUCKET <<'LIFECYCLE_EOF'"
        echo '{"rule": [{"action": {"type": "Delete"}, "condition": {"age": 90, "matchesPrefix": ["temp/"]}}]}'
        echo "LIFECYCLE_EOF"
    else
        gsutil lifecycle set - "$ARTIFACTS_BUCKET" <<'LIFECYCLE_EOF'
{
  "rule": [
    {"action": {"type": "Delete"}, "condition": {"age": 90, "matchesPrefix": ["temp/"]}}
  ]
}
LIFECYCLE_EOF
    fi
    log_info "Created bucket with lifecycle policy: $ARTIFACTS_BUCKET"
else
    log_info "Bucket exists: $ARTIFACTS_BUCKET"
fi

# =============================================================================
# Artifact Registry Repository
# =============================================================================

log_section "Configuring Artifact Registry"

REPO_NAME="nanochat"
REPO_LOCATION="$REGION"

if gcloud artifacts repositories describe "$REPO_NAME" \
    --location="$REPO_LOCATION" &> /dev/null 2>&1; then
    log_info "Using existing repository: $REPO_NAME"
else
    log_info "Creating Artifact Registry repository: $REPO_NAME"
    run_cmd gcloud artifacts repositories create "$REPO_NAME" \
        --repository-format=docker \
        --location="$REPO_LOCATION" \
        --description="nanochat training containers"
fi

# Configure docker authentication
log_info "Configuring docker authentication..."
run_cmd gcloud auth configure-docker "${REPO_LOCATION}-docker.pkg.dev" --quiet

# =============================================================================
# Tensorboard Instance (Optional)
# =============================================================================

log_section "Tensorboard Setup"

TB_INSTANCE_NAME="nanochat-tensorboard"
if gcloud ai tensorboards list --region="$REGION" --filter="displayName:$TB_INSTANCE_NAME" --format="value(name)" 2>/dev/null | grep -q .; then
    log_info "Tensorboard instance exists: $TB_INSTANCE_NAME"
else
    log_info "Creating Tensorboard instance: $TB_INSTANCE_NAME"
    run_cmd gcloud ai tensorboards create \
        --display-name="$TB_INSTANCE_NAME" \
        --region="$REGION" || log_warn "Could not create Tensorboard instance (may require additional permissions)"
fi

# =============================================================================
# Secret Manager for WandB API Key (Optional)
# =============================================================================

log_section "Secret Manager Setup"

WANDB_SECRET_NAME="wandb-api-key"

if gcloud secrets describe "$WANDB_SECRET_NAME" &> /dev/null 2>&1; then
    log_info "WandB secret exists: $WANDB_SECRET_NAME"
else
    log_info "Creating WandB API key secret placeholder..."
    if [ "$DRY_RUN" = true ]; then
        echo "[DRY-RUN] echo -n 'placeholder' | gcloud secrets create $WANDB_SECRET_NAME --data-file=- --replication-policy=automatic"
    else
        echo -n "placeholder" | gcloud secrets create "$WANDB_SECRET_NAME" \
            --data-file=- \
            --replication-policy="automatic" 2>/dev/null || true
    fi
    log_warn "Created placeholder secret. Update with your actual WandB API key:"
    log_warn "  echo -n 'YOUR_WANDB_API_KEY' | gcloud secrets versions add $WANDB_SECRET_NAME --data-file=-"
fi

# Grant service account access to the secret
run_cmd gcloud secrets add-iam-policy-binding "$WANDB_SECRET_NAME" \
    --member="serviceAccount:$SA_EMAIL" \
    --role="roles/secretmanager.secretAccessor" \
    --quiet 2>/dev/null || true

# =============================================================================
# Budget Alert (Optional)
# =============================================================================

log_section "Budget Alerts"

read -p "Set up budget alert? (y/N): " setup_budget
if [[ "$setup_budget" =~ ^[Yy]$ ]]; then
    BILLING_ACCOUNT_ID=$(gcloud billing projects describe "$PROJECT_ID" --format="value(billingAccountName)" | sed 's/billingAccounts\///')

    if [ -n "$BILLING_ACCOUNT_ID" ]; then
        read -p "Monthly budget amount (USD, default=200): " budget_amount
        budget_amount="${budget_amount:-200}"

        run_cmd gcloud billing budgets create \
            --billing-account="$BILLING_ACCOUNT_ID" \
            --display-name="nanochat-training-budget" \
            --budget-amount="${budget_amount}USD" \
            --threshold-rule=percent=50 \
            --threshold-rule=percent=90 \
            --threshold-rule=percent=100 \
            --filter-projects="projects/$PROJECT_ID" 2>/dev/null || log_warn "Could not create budget (may already exist or require permissions)"

        log_info "Budget alert configured for \$${budget_amount}/month"
    else
        log_warn "Could not determine billing account for budget setup"
    fi
fi

# =============================================================================
# Output Summary
# =============================================================================

log_section "Setup Complete"

echo ""
echo "=============================================="
echo "GCP Setup Complete!"
echo "=============================================="
echo ""
echo "Project ID:        $PROJECT_ID"
echo "Region:            $REGION"
echo "Service Account:   $SA_EMAIL"
echo ""
echo "Storage Buckets:"
echo "  Data:         $DATA_BUCKET"
echo "  Checkpoints:  $CHECKPOINT_BUCKET"
echo "  Artifacts:    $ARTIFACTS_BUCKET"
echo ""
echo "Container Registry:"
echo "  ${REPO_LOCATION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}"
echo ""
echo "Next steps:"
echo "  1. Copy deployment/.env.example to deployment/.env and fill in values"
echo ""
echo "  2. (Optional) Set your WandB API key:"
echo "     echo -n 'YOUR_WANDB_API_KEY' | gcloud secrets versions add wandb-api-key --data-file=-"
echo ""
echo "  3. Build and push the training container:"
echo "     cd deployment/training && ./docker-build.sh"
echo ""
echo "  4. Prepare and upload training data:"
echo "     python -m nanochat.dataset -n 370"
echo "     gsutil -m cp -r ~/.cache/nanochat/data_shards $DATA_BUCKET/fineweb/"
echo "     gsutil -m cp -r ~/.cache/nanochat/tokenizer.json $DATA_BUCKET/tokenizer/"
echo ""
echo "  5. Submit a training job:"
echo "     python deployment/training/submit_job.py --config speedrun --dry-run"
echo ""
