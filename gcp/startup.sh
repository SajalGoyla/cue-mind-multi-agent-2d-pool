#!/bin/bash
# GCE startup script (runs as root on every boot): fetch the latest pipeline from the bucket and
# run it as a systemd service, so it survives restarts and resumes where it stopped.
B=$(curl -s -H Metadata-Flavor:Google \
    http://metadata.google.internal/computeMetadata/v1/instance/attributes/cuemind-bucket)
for i in $(seq 1 90); do  # wait for Cloud NAT / network
  gcloud storage cp -q "gs://$B/pipeline.sh" /opt/cm-pipeline.sh && break
  sleep 10
done
cat > /etc/systemd/system/cuemind-pipeline.service <<UNIT
[Unit]
Description=CueMind LoRA pipeline
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart=/bin/bash /opt/cm-pipeline.sh $B
StandardOutput=append:/var/log/cuemind-pipeline.log
StandardError=append:/var/log/cuemind-pipeline.log
UNIT
systemctl daemon-reload
systemctl start --no-block cuemind-pipeline.service
