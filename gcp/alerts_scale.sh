#!/usr/bin/env bash
# Email alerts for the 32B runs (run locally once):
#   PROJECT=... ALERT_EMAIL=... bash gcp/alerts_scale.sh
# 1. every entry the pipeline writes to the log "cuemind-alerts" (boot, stage done, retry, stop);
# 2. no heartbeat entry (log "cuemind-heartbeat", every 5 min while the pipeline runs) for 60 min:
#    the VM is down or stuck (a spot preemption is normally restarted within 10 min).
# Remove: gcloud alpha monitoring policies list / delete; gcloud logging metrics delete cuemind_heartbeat.
set -euo pipefail
P=${PROJECT:?set PROJECT}; E=${ALERT_EMAIL:?set ALERT_EMAIL}
TMP=gcp/.tmp_alerts; mkdir -p $TMP   # relative: gcloud/python may be Windows programs
gcloud services enable monitoring.googleapis.com logging.googleapis.com --project "$P" --quiet

CH=$(gcloud beta monitoring channels list --project "$P" --filter="labels.email_address=\"$E\" AND type=\"email\"" \
       --format='value(name)' | head -1)
[ -n "$CH" ] || CH=$(gcloud beta monitoring channels create --project "$P" --type=email \
       --display-name="CueMind alerts" --channel-labels=email_address="$E" --format='value(name)')
echo "channel: $CH"

cat > "$TMP/status.json" <<EOF
{
  "displayName": "CueMind 32B: pipeline status",
  "combiner": "OR",
  "conditions": [{
    "displayName": "cuemind-alerts log entry",
    "conditionMatchedLog": {"filter": "logName=\"projects/$P/logs/cuemind-alerts\""}
  }],
  "alertStrategy": {"notificationRateLimit": {"period": "300s"}, "autoClose": "1800s"},
  "notificationChannels": ["$CH"],
  "documentation": {"content": "Progress: gcloud storage cat gs://cuemind-runs-487106/progress.txt --project $P", "mimeType": "text/markdown"}
}
EOF

gcloud logging metrics describe cuemind_heartbeat --project "$P" > /dev/null 2>&1 \
  || gcloud logging metrics create cuemind_heartbeat --project "$P" \
       --description="CueMind pipeline heartbeat (every 5 min)" \
       --log-filter="logName=\"projects/$P/logs/cuemind-heartbeat\""
cat > "$TMP/silent.json" <<EOF
{
  "displayName": "CueMind 32B: no heartbeat for 60 min",
  "combiner": "OR",
  "conditions": [{
    "displayName": "heartbeat absent",
    "conditionAbsent": {
      "filter": "metric.type=\"logging.googleapis.com/user/cuemind_heartbeat\" AND resource.type=\"gce_instance\"",
      "duration": "3600s",
      "aggregations": [{"alignmentPeriod": "600s", "perSeriesAligner": "ALIGN_COUNT"}]
    }
  }],
  "notificationChannels": ["$CH"],
  "documentation": {"content": "Expected once the runs finish (the VM stops). Otherwise the VM is down or stuck: check progress.txt / heartbeat.txt in the bucket.", "mimeType": "text/markdown"}
}
EOF
for f in status silent; do
  name=$(grep -m1 '"displayName"' "$TMP/$f.json" | cut -d'"' -f4)
  if [ -z "$(gcloud alpha monitoring policies list --project "$P" --filter="displayName=\"$name\"" --format='value(name)')" ]; then
    gcloud alpha monitoring policies create --project "$P" --policy-from-file="$TMP/$f.json" --format='value(name)'
  fi
done
echo "alerts set up for $E"
