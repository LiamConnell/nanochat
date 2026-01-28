#!/bin/bash
# =============================================================================
# Set up budget alerts and monitoring for nanochat training
# =============================================================================
# This script creates budget alerts at different tiers to help control costs.
#
# Usage:
#   ./setup_alerts.sh
#   ./setup_alerts.sh --budget 500
# =============================================================================

set -euo pipefail

# Configuration
PROJECT_ID="${GCP_PROJECT_ID:-nanochat-training}"
DEFAULT_BUDGET="${1:-200}"

# Color output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }

# Get billing account
BILLING_ACCOUNT=$(gcloud billing projects describe "$PROJECT_ID" --format="value(billingAccountName)" 2>/dev/null | sed 's/billingAccounts\///')

if [ -z "$BILLING_ACCOUNT" ]; then
    echo "Error: Could not determine billing account for project $PROJECT_ID"
    echo "Make sure billing is enabled for the project."
    exit 1
fi

log_info "Project: $PROJECT_ID"
log_info "Billing Account: $BILLING_ACCOUNT"

# =============================================================================
# Create Budget Alerts
# =============================================================================

create_budget() {
    local name=$1
    local amount=$2
    local description=$3

    log_info "Creating budget alert: $name (\$$amount)"

    gcloud billing budgets create \
        --billing-account="$BILLING_ACCOUNT" \
        --display-name="$name" \
        --budget-amount="${amount}USD" \
        --threshold-rule=percent=50 \
        --threshold-rule=percent=75 \
        --threshold-rule=percent=90 \
        --threshold-rule=percent=100 \
        --filter-projects="projects/$PROJECT_ID" \
        2>/dev/null || {
        log_warn "Budget '$name' may already exist or failed to create"
    }
}

echo ""
echo "=============================================="
echo "Creating Budget Alerts"
echo "=============================================="
echo ""

# Speedrun tier alert ($100)
create_budget "nanochat-speedrun" "100" "Alert for ~\$100 speedrun training jobs"

# Run1000 tier alert ($1000)
create_budget "nanochat-run1000" "1000" "Alert for ~\$1000 full training jobs"

# Custom monthly budget
if [ "$DEFAULT_BUDGET" != "100" ] && [ "$DEFAULT_BUDGET" != "1000" ]; then
    create_budget "nanochat-monthly" "$DEFAULT_BUDGET" "Monthly budget for nanochat project"
fi

echo ""
log_info "Budget alerts configured!"
echo ""
echo "To view budgets:"
echo "  https://console.cloud.google.com/billing/budgets?project=$PROJECT_ID"
echo ""
echo "To receive email notifications, configure notification channels in the console."
echo ""

# =============================================================================
# List Current Budgets
# =============================================================================

echo "Current budgets for this billing account:"
gcloud billing budgets list --billing-account="$BILLING_ACCOUNT" \
    --filter="displayName~nanochat" \
    --format="table(displayName, amount.specifiedAmount.units, allUpdatesRule.schemaVersion)" \
    2>/dev/null || log_warn "Could not list budgets"
