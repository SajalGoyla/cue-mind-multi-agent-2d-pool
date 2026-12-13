#!/usr/bin/env bash
# Launch the v3-B fine-tuning pipeline (docs/plans/PLAN_LORA_V3B.md) on GCP in one go (run locally from
# the repo root, branch main). Needs results/lora3b_artifacts/adapters/sa (the v2 SA adapter).
#   PROJECT=<your-project> bash gcp/launch.sh
# Creates: bucket, IAP SSH firewall rule, one L4 VM (on-demand first, spot only if no on-demand
# capacity), Cloud NAT in the VM's region, and for a spot VM a Cloud Scheduler job that starts the
# VM again every 10 minutes if it was preempted (the pipeline pauses it when done). The VM runs
# gcp/pipeline.sh by itself and shuts down when finished. Remove everything with gcp/teardown.sh.
#   PROJECT=<your-project> PIPELINE=gcp/pipeline_pilot.sh bash gcp/launch.sh   # the memory pilot
set -euo pipefail
P=${PROJECT:?set PROJECT to your GCP project id}; B=${BUCKET:-$P-lora}; VM=cuemind-lora
PIPE=${PIPELINE:-gcp/pipeline.sh}; BRANCH=${BRANCH:-main}
ZONES="us-central1-a us-central1-b us-central1-c us-east4-a us-east4-c us-east1-b us-east1-c us-east1-d us-west1-a us-west1-b us-west4-a us-west4-c europe-west4-a europe-west4-b europe-west4-c"
q() { "$@" --project "$P" --quiet < /dev/null; }

git diff --quiet HEAD -- || { echo "commit your changes first (the VM runs the committed branch)"; exit 1; }
PN=$(gcloud projects describe "$P" --format='value(projectNumber)')
SA="$PN-compute@developer.gserviceaccount.com"

# 1. bucket + access for the VM's service account
gcloud storage buckets describe "gs://$B" --project "$P" > /dev/null 2>&1 \
  || q gcloud storage buckets create "gs://$B" --location us-central1 --uniform-bucket-level-access
q gcloud storage buckets add-iam-policy-binding "gs://$B" --member "serviceAccount:$SA" \
    --role roles/storage.objectAdmin > /dev/null

# 2. code + pipeline
TMP=$(mktemp -d)
git bundle create "$TMP/cuemind.bundle" "$BRANCH" 2> /dev/null
q gcloud storage cp "$TMP/cuemind.bundle" "gs://$B/code/cuemind.bundle"
q gcloud storage cp "$PIPE" "gs://$B/pipeline.sh"
echo "pipeline: $PIPE, branch: $BRANCH"
echo "code: $(git log -1 --format='%h %s')"
A=results/lora3b_artifacts/adapters/sa
test -f $A/adapter_model.safetensors || { echo "missing $A (the v2 SA adapter)"; exit 1; }
q gcloud storage rsync -r $A "gs://$B/inputs/sa_v2" > /dev/null

# 3. SSH through IAP (for inspection only; the VM has no public IP)
gcloud compute firewall-rules describe allow-iap-ssh --project "$P" > /dev/null 2>&1 \
  || q gcloud compute firewall-rules create allow-iap-ssh --network default --direction INGRESS \
       --allow tcp:22 --source-ranges 35.235.240.0/20

# 4. VM: on-demand first, then spot
COMMON=(--machine-type g2-standard-8 --image-family common-cu129-ubuntu-2204-nvidia-580
        --image-project deeplearning-platform-release --boot-disk-size 200GB --boot-disk-type pd-balanced
        --no-address --scopes cloud-platform --metadata "cuemind-bucket=$B"
        --metadata-from-file startup-script=gcp/startup.sh)
ZONE=""; MODEL=""
for prov in STANDARD SPOT; do
  for z in $ZONES; do
    if [ $prov = STANDARD ]; then EXTRA=(--maintenance-policy TERMINATE --restart-on-failure)
    else EXTRA=(--provisioning-model SPOT --instance-termination-action STOP --maintenance-policy TERMINATE); fi
    if q gcloud compute instances create $VM --zone "$z" "${COMMON[@]}" "${EXTRA[@]}" > /dev/null 2> "$TMP/err"; then
      ZONE=$z; MODEL=$prov; break 2
    fi
    echo "  $prov $z: $(grep -o -E 'ZONE_RESOURCE_POOL_EXHAUSTED[A-Z_]*|STOCKOUT|QUOTA[A-Z_]*|does not exist|not supported|Invalid[^.]*' "$TMP/err" | head -1)"
  done
done
[ -n "$ZONE" ] || { echo "no L4 capacity anywhere"; cat "$TMP/err"; exit 2; }
REGION=${ZONE%-*}
echo "VM $VM created: $MODEL in $ZONE"

# 5. Cloud NAT in that region (outbound internet without a public IP)
gcloud compute routers describe cuemind-router --region "$REGION" --project "$P" > /dev/null 2>&1 \
  || q gcloud compute routers create cuemind-router --network default --region "$REGION"
gcloud compute routers nats describe cuemind-nat --router cuemind-router --region "$REGION" --project "$P" > /dev/null 2>&1 \
  || q gcloud compute routers nats create cuemind-nat --router cuemind-router --region "$REGION" \
       --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges
# 6. spot only: restart the VM after a preemption (Cloud Scheduler, every 10 minutes)
if [ "$MODEL" = SPOT ]; then
  R=$REGION; RS=cuemind-restarter@$P.iam.gserviceaccount.com
  q gcloud services enable cloudscheduler.googleapis.com
  gcloud iam service-accounts describe $RS --project "$P" > /dev/null 2>&1 \
    || q gcloud iam service-accounts create cuemind-restarter --display-name "Restart the CueMind spot VM"
  for i in $(seq 1 12); do  # a new service account takes a moment to become usable in IAM
    q gcloud projects add-iam-policy-binding "$P" --member "serviceAccount:$RS" \
        --role roles/compute.instanceAdmin.v1 --condition=None > /dev/null 2>&1 && break
    sleep 10
  done
  q gcloud projects add-iam-policy-binding "$P" --member "serviceAccount:$SA" \
      --role roles/cloudscheduler.admin --condition=None > /dev/null
  gcloud scheduler jobs delete cuemind-restart --location us-central1 --project "$P" --quiet < /dev/null > /dev/null 2>&1 || true
  q gcloud scheduler jobs create http cuemind-restart --location us-central1 --schedule "*/10 * * * *" \
    --uri "https://compute.googleapis.com/compute/v1/projects/$P/zones/$ZONE/instances/$VM/start" \
    --http-method POST --oauth-service-account-email "$RS" > /dev/null
  echo "restart job: $(gcloud scheduler jobs describe cuemind-restart --location us-central1 --project "$P" --format='value(state,schedule)' < /dev/null)"
fi
echo "ZONE=$ZONE MODEL=$MODEL BUCKET=$B" | tee gcp/.last_launch
echo "progress: gcloud storage cat gs://$B/progress.txt"
