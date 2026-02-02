# Nanochat

This repository is a fork. GitHub issues should ALWAYS be read from and written to `LiamConnell/nanochat`.

When using `gh` commands for issues, always specify the repo explicitly:
- `gh issue list -R LiamConnell/nanochat`
- `gh issue view <number> -R LiamConnell/nanochat`
- `gh issue create -R LiamConnell/nanochat`

---

## Experiment Tracking

**Experiments are tracked as GitHub issues** with the `Experiment` label. This enables automated monitoring via the experiment monitor agent.

### Creating a New Experiment

1. **Create a GitHub issue** with the following structure:
   ```bash
   gh issue create -R LiamConnell/nanochat \
     --title "Experiment: <Descriptive Name> (<Date>)" \
     --label "Experiment" --label "Running" \
     --body "$(cat <<'EOF'
   # <Experiment Title>

   **Date:** YYYY-MM-DD
   **Status:** Running

   ## Hypothesis
   <What you're trying to learn or validate>

   ## Setup
   - **Model**: <model name/size>
   - **Config**: <config file or parameters>
   - **Hardware**: <GPU type, region>

   ## VertexAI Job
   **Job ID:** `<job_id>`
   **Full Resource Name:** `projects/<project>/locations/<region>/customJobs/<job_id>`

   ## Monitoring
   ```bash
   gcloud ai custom-jobs describe <job_id> --region=<region>
   gcloud logging read 'resource.type="ml_job" AND resource.labels.job_id="<job_id>"' --limit=50
   ```

   ## Results
   <To be filled in when complete>

   ## Conclusions
   <To be filled in when complete>
   EOF
   )"
   ```

2. **Required labels for running experiments:**
   - `Experiment` - Identifies this as an experiment
   - `Running` - Indicates the experiment is active

3. **Include the VertexAI Job ID** in the issue body so the experiment monitor can track it.

### Experiment Lifecycle Labels

| Label | Description |
|-------|-------------|
| `Experiment` | Base label for all experiments |
| `Running` | Experiment currently running |
| `Checking` | Monitor is checking status |
| `Complete` | Experiment finished (success or failure) |

### Automated Monitoring

An experiment monitor agent runs every 30 minutes and:
1. Finds issues with `Experiment` + `Running` labels
2. Extracts the VertexAI job ID from the issue
3. Checks job status via `gcloud ai custom-jobs describe`
4. Posts updates as comments when the job completes
5. Changes label to `Complete` when finished

### Viewing Experiments

```bash
# List all experiments
gh issue list -R LiamConnell/nanochat --label "Experiment"

# List running experiments
gh issue list -R LiamConnell/nanochat --label "Experiment" --label "Running"

# List completed experiments
gh issue list -R LiamConnell/nanochat --label "Experiment" --label "Complete"
```

---

## GCP Deployment Operations Guide

### Quick Reference

**Initial Setup (one-time)**
```bash
export GCP_PROJECT_ID=your-project-id
./deployment/setup-gcp.sh
cp deployment/.env.example deployment/.env  # Edit with your values
```

**Build Container**
```bash
cd deployment/training && ./docker-build.sh
```

**Submit Training Jobs**
```bash
# ALWAYS dry-run first
python deployment/training/submit_job.py --config speedrun --dry-run

# Then submit
python deployment/training/submit_job.py --config speedrun --wandb-run my-run
```

**Check Job Status**
```bash
gcloud ai custom-jobs describe JOB_ID --region=us-central1
gcloud logging read "resource.type=ml_job AND resource.labels.job_id=JOB_ID" --limit=100
```

**Download Checkpoints**
```bash
python deployment/storage/gcs_checkpoint_manager.py download \
    --gcs gs://BUCKET/checkpoints/d20 \
    --local ~/.cache/nanochat/base_checkpoints/d20
```

### Common Commands

| Task | Command |
|------|---------|
| Estimate cost | `python deployment/monitoring/cost_estimator.py --depth 20` |
| Compare depths | `python deployment/monitoring/cost_estimator.py --compare` |
| List checkpoints | `python deployment/storage/gcs_checkpoint_manager.py list --gcs gs://BUCKET/checkpoints/d20` |
| Upload checkpoints | `python deployment/storage/gcs_checkpoint_manager.py upload --local PATH --gcs gs://BUCKET/PATH` |
| Set up budget alerts | `./deployment/monitoring/setup_alerts.sh` |

### Available Configs

| Config | Model | Est. Cost | Duration | Usage |
|--------|-------|-----------|----------|-------|
| `speedrun` | d20 (~561M) | ~$100 | ~4 hours | `--config speedrun` |
| `run1000` | d32 (~1.5B) | ~$1000 | ~42 hours | `--config run1000` |
| `distillation` | varies | varies | varies | `--config distillation` |

### Troubleshooting

**GPU Quota Issues**
```bash
# Check current quota
gcloud compute regions describe us-central1 --format="json" | jq '.quotas[] | select(.metric | contains("GPU"))'
# Request increase at: https://console.cloud.google.com/iam-admin/quotas
```

**Container Build Failures**
```bash
gcloud auth configure-docker us-central1-docker.pkg.dev
gcloud artifacts repositories get-iam-policy nanochat --location=us-central1
```

**Job Submission Errors**
```bash
gcloud ai custom-jobs describe JOB_ID --region=us-central1
gcloud logging read "resource.type=ml_job" --limit=50 --format="table(timestamp,textPayload)"
```

### Best Practices

1. **Always use `--dry-run` first** - Preview job config before submitting
2. **Check cost estimates** - Run `cost_estimator.py` before large runs
3. **Set up budget alerts** - Run `setup_alerts.sh` to avoid surprise costs
4. **Store secrets properly** - Use Secret Manager for WandB API keys, not env vars
5. **Monitor logs** - Stream logs during training to catch issues early
