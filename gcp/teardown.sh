#!/usr/bin/env bash
# Delete everything gcp/launch.sh created. Download results first (gcp/fetch.sh).
#   PROJECT=<your-project> bash gcp/teardown.sh            # VM, disk, NAT, router, firewall rule, SSH keys
#   PROJECT=<your-project> bash gcp/teardown.sh --bucket   # ... and the bucket
set -uo pipefail
P=${PROJECT:?set PROJECT to your GCP project id}; B=${BUCKET:-$P-lora}; VM=cuemind-lora
q() { "$@" --project "$P" --quiet < /dev/null; }
for z in $(gcloud compute instances list --project "$P" --filter="name=$VM" --format='value(zone.basename())'); do
  q gcloud compute instances delete $VM --zone "$z" && echo "deleted VM in $z"
done
for r in $(gcloud compute routers list --project "$P" --filter="name=cuemind-router" --format='value(region.basename())'); do
  q gcloud compute routers delete cuemind-router --region "$r" && echo "deleted router + NAT in $r"
done
q gcloud compute firewall-rules delete allow-iap-ssh > /dev/null 2>&1 && echo "deleted firewall rule"
q gcloud scheduler jobs delete cuemind-restart --location us-central1 > /dev/null 2>&1 && echo "deleted restart job"
q gcloud iam service-accounts delete "cuemind-restarter@$P.iam.gserviceaccount.com" > /dev/null 2>&1 && echo "deleted restarter account"
q gcloud compute project-info remove-metadata --keys ssh-keys > /dev/null 2>&1
PN=$(gcloud projects describe "$P" --format='value(projectNumber)' < /dev/null)
q gcloud projects remove-iam-policy-binding "$P" --member "serviceAccount:$PN-compute@developer.gserviceaccount.com" \
    --role roles/cloudscheduler.admin --condition=None > /dev/null 2>&1 && echo "removed the VM account's scheduler role"
for m in $(gcloud projects get-iam-policy "$P" --format=json < /dev/null | python3 -c "import json,sys; \
    print(' '.join(m for b in json.load(sys.stdin)['bindings'] if b['role'] == 'roles/compute.instanceAdmin.v1' \
    for m in b['members'] if 'cuemind-restarter' in m))"); do
  q gcloud projects remove-iam-policy-binding "$P" --member "$m" --role roles/compute.instanceAdmin.v1 \
      --condition=None > /dev/null 2>&1 && echo "removed restarter binding"
done
if [ "${1:-}" = --bucket ]; then q gcloud storage rm -r "gs://$B" > /dev/null && echo "deleted bucket"; fi
echo "remaining: instances=$(gcloud compute instances list --project "$P" --format='value(name)' | wc -l) \
disks=$(gcloud compute disks list --project "$P" --format='value(name)' | wc -l) \
routers=$(gcloud compute routers list --project "$P" --format='value(name)' | wc -l) \
addresses=$(gcloud compute addresses list --project "$P" --format='value(name)' | wc -l)"
