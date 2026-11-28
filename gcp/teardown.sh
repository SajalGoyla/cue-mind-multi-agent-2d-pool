#!/usr/bin/env bash
# Delete everything gcp/launch.sh created. Download results first (gcp/fetch.sh).
#   bash gcp/teardown.sh            # VM, disk, NAT, router, firewall rule, SSH keys
#   bash gcp/teardown.sh --bucket   # ... and the bucket
set -uo pipefail
P=${PROJECT:-cuemind-516017}; B=${BUCKET:-$P-lora}; VM=cuemind-lora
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
if [ "${1:-}" = --bucket ]; then q gcloud storage rm -r "gs://$B" > /dev/null && echo "deleted bucket"; fi
echo "remaining: instances=$(gcloud compute instances list --project "$P" --format='value(name)' | wc -l) \
disks=$(gcloud compute disks list --project "$P" --format='value(name)' | wc -l) \
routers=$(gcloud compute routers list --project "$P" --format='value(name)' | wc -l) \
addresses=$(gcloud compute addresses list --project "$P" --format='value(name)' | wc -l)"
