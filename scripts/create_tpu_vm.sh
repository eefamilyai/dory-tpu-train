#!/bin/bash
# Create a TPU v6e-4 VM, trying zones in order until one has capacity. Run where gcloud is set up.
#   PROJECT=my-project NAME=dory-v6e bash scripts/create_tpu_vm.sh
# tpu-ubuntu2204-base is the image this run used (everything else comes from bootstrap_vm.sh).
# Google documents v2-alpha-tpuv6e as the v6e runtime; set VERSION=v2-alpha-tpuv6e to use it.
set -u
: "${PROJECT:?set PROJECT}"
NAME=${NAME:-dory-v6e}
ACC=${ACC:-v6e-4}
VERSION=${VERSION:-tpu-ubuntu2204-base}
ZONES=${ZONES:-"europe-west4-a us-east5-a us-east5-b us-central1-a us-south1-a asia-northeast1-b"}
gcloud services enable tpu.googleapis.com --project "$PROJECT"
while true; do
  for z in $ZONES; do
    echo "[$(date -u +%T)] trying $z"
    if gcloud compute tpus tpu-vm create "$NAME" --project "$PROJECT" --zone "$z" \
         --accelerator-type "$ACC" --version "$VERSION" --quiet; then
      echo "created $NAME in $z"
      echo "ssh: gcloud compute tpus tpu-vm ssh $NAME --project $PROJECT --zone $z"
      exit 0
    fi
  done
  sleep 60
done
