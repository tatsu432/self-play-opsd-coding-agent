#!/usr/bin/env bash
# Run from EC2 user data with the instance shutdown behavior set to terminate.
# The root-owned launch directory contains stage.sh and run.sh. Both run as the
# unprivileged workload user. Only the supervisor writes the terminal receipt.
set -euo pipefail
umask 077

if [[ $# != 6 ]]; then
    echo "usage: $0 LAUNCH_DIR USER STAGING_MINUTES RUN_MINUTES BUCKET RESULT_PREFIX" >&2
    exit 2
fi

launch_dir=$1
workload_user=$2
stage_minutes=$3
run_minutes=$4
bucket=$5
prefix=$6
[[ $stage_minutes =~ ^[1-9][0-9]{0,2}$ && $run_minutes =~ ^[1-9][0-9]{0,2}$ ]]
[[ $prefix =~ ^research/diagnostics/[a-zA-Z0-9_-]+$ ]]
[[ $workload_user != root ]]
terminate_instance=${SELFPLAY_TERMINATE_INSTANCE_ID:-}
if [[ -n $terminate_instance ]]; then
    [[ $terminate_instance =~ ^i-[a-f0-9]{17}$ && -n ${AWS_REGION:-} ]]
fi

# Arm the host deadline before touching data or starting a dependency install.
# Include a few minutes to publish the small results even after a program timeout.
hard_minutes=$((stage_minutes + run_minutes + 5))
shutdown -P "+$hard_minutes"
started=$(date -u +%FT%TZ)
phase=preflight
spool=""

finish() {
    local result=$?
    trap - EXIT
    trap '' HUP INT TERM
    set +e
    local receipt_result=0
    if [[ -n $spool ]]; then
        # Read as the workload user so an output path cannot expose a host-only file.
        local name checksum payload
        for name in frozen.json diagnostics.json verifier-progress.json; do
            local file="$launch_dir/output/$name"
            if [[ -f $file && ! -L $file ]]; then
                payload="$spool/$name"
                if ! timeout -k 2s 10s runuser -u "$workload_user" -- head -c 1048577 "$file" > "$payload" ||
                    [[ ! -s $payload || $(wc -c < "$payload") -gt 1048576 ]]; then
                    receipt_result=1
                    continue
                fi
                checksum=$(openssl dgst -sha256 -binary "$payload" | openssl base64 -A)
                timeout -k 5s 45s aws s3api put-object --bucket "$bucket" \
                    --key "$prefix/$name" --body "$payload" --if-none-match '*' \
                    --server-side-encryption AES256 --checksum-sha256 "$checksum" \
                    > "$spool/$name.upload.json" || receipt_result=1
            fi
        done
        printf '{"phase":"%s","exit_code":%d,"artifact_upload_failed":%d,"started_at":"%s","ended_at":"%s"}\n' \
            "$phase" "$result" "$receipt_result" "$started" "$(date -u +%FT%TZ)" > "$spool/status.json"
        checksum=$(openssl dgst -sha256 -binary "$spool/status.json" | openssl base64 -A)
        timeout -k 5s 45s aws s3api put-object --bucket "$bucket" \
            --key "$prefix/status.json" --body "$spool/status.json" --if-none-match '*' \
            --server-side-encryption AES256 --checksum-sha256 "$checksum" > /dev/null ||
            receipt_result=1
    else
        receipt_result=1
    fi
    # The exact-instance role lets the host request termination directly after upload.
    # Keep the host and scheduler deadlines even if this control-plane call fails.
    if [[ -n $terminate_instance ]]; then
        timeout -k 3s 25s aws ec2 terminate-instances \
            --region "$AWS_REGION" --instance-ids "$terminate_instance" \
            --query 'TerminatingInstances[0].CurrentState.Name' --output text ||
            echo "Immediate EC2 termination request failed; using the host shutdown." >&2
    fi
    shutdown -P now
    if [[ $result == 0 && $receipt_result != 0 ]]; then
        exit 74
    fi
    exit "$result"
}
trap finish EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
spool=$(mktemp -d)
cd "$launch_dir"
phase=staging
timeout -k 20s "${stage_minutes}m" runuser -u "$workload_user" -- bash ./stage.sh
phase=workload
timeout -k 30s "${run_minutes}m" runuser -u "$workload_user" -- bash ./run.sh
test -s "$launch_dir/output/frozen.json"
test -s "$launch_dir/output/diagnostics.json"
phase=completed
