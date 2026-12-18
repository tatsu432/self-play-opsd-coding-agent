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

# Arm the host deadline before touching data or starting a dependency install.
# Include a few minutes to publish the small results even after a program timeout.
hard_minutes=$((stage_minutes + run_minutes + 5))
shutdown -h "+$hard_minutes"
started=$(date -u +%FT%TZ)
phase=preflight
spool=""

finish() {
    local result=$?
    trap - EXIT
    trap '' HUP INT TERM
    set +e
    if [[ -n $spool ]]; then
        # Keep stdout from the job and its private inputs out of the archive.
        local name checksum receipt_result=0
        for name in frozen.json diagnostics.json; do
            local file="$launch_dir/output/$name"
            if [[ -f $file && ! -L $file ]]; then
                checksum=$(openssl dgst -sha256 -binary "$file" | openssl base64 -A)
                timeout -k 5s 45s aws s3api put-object --bucket "$bucket" \
                    --key "$prefix/$name" --body "$file" --if-none-match '*' \
                    --server-side-encryption AES256 --checksum-sha256 "$checksum" \
                    > "$spool/$name.upload.json" || receipt_result=1
            fi
        done
        printf '{"phase":"%s","exit_code":%d,"artifact_upload_failed":%d,"started_at":"%s","ended_at":"%s"}\n' \
            "$phase" "$result" "$receipt_result" "$started" "$(date -u +%FT%TZ)" > "$spool/status.json"
        checksum=$(openssl dgst -sha256 -binary "$spool/status.json" | openssl base64 -A)
        timeout -k 5s 45s aws s3api put-object --bucket "$bucket" \
            --key "$prefix/status.json" --body "$spool/status.json" --if-none-match '*' \
            --server-side-encryption AES256 --checksum-sha256 "$checksum" > /dev/null
    fi
    # The host deadline remains active if the immediate shutdown request fails.
    shutdown -h now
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
