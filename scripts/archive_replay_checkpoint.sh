#!/usr/bin/env bash
# Publish one private shared-policy checkpoint from encrypted staging storage.
set -euo pipefail
umask 077

if [[ $# != 5 && $# != 6 ]]; then
    echo "usage: $0 CHECKPOINT_DIR MARKER_SHA256 BUCKET RUN_PREFIX RECEIPT [COMMITTED_BATCH]" >&2
    exit 2
fi
checkpoint=$1
marker_sha=$2
bucket=$3
prefix=$4
receipt=$5
batch=${6:-}
[[ $marker_sha =~ ^[a-f0-9]{64}$ && $prefix =~ ^research/diagnostics/[a-zA-Z0-9_-]+$ ]]
[[ -d $checkpoint && ! -L $checkpoint && ! -e $receipt ]]

hash() {
    openssl dgst -sha256 -r "$1" | awk '{print $1}'
}

for name in complete.json metadata.json state.pt; do
    if [[ ! -f $checkpoint/$name || -L $checkpoint/$name ]]; then
        echo "Expected a regular checkpoint file: $name" >&2
        exit 1
    fi
done
if [[ $(hash "$checkpoint/complete.json") != "$marker_sha" ]]; then
    echo "Checkpoint marker checksum differs" >&2
    exit 1
fi
jq -e '.files | keys == ["metadata.json", "state.pt"]' "$checkpoint/complete.json" > /dev/null
for name in metadata.json state.pt; do
    expected=$(jq -er --arg name "$name" '.files[$name]' "$checkpoint/complete.json")
    if [[ $(hash "$checkpoint/$name") != "$expected" ]]; then
        echo "Checkpoint payload checksum differs: $name" >&2
        exit 1
    fi
done

# tar resolves each relative -C from the directory selected by the previous -C.
receipt_dir=$(cd "$(dirname "$receipt")" && pwd -P)
spool=$(mktemp -d "$receipt_dir/.checkpoint-upload.XXXXXX")
trap 'rm -r -- "$spool"' EXIT
batch_sha=""
batch_name=""
members=(complete.json metadata.json state.pt)
if [[ -n $batch ]]; then
    batch_name=$(jq -er '.batch.path | select(test("^[0-9]+[.]json$"))' "$checkpoint/metadata.json")
    batch_sha=$(jq -er '.batch.sha256 | select(test("^[a-f0-9]{64}$"))' "$checkpoint/metadata.json")
    [[ -f $batch && ! -L $batch && ${batch##*/} == "$batch_name" ]]
    install -m 0600 "$batch" "$spool/$batch_name"
    if [[ $(hash "$spool/$batch_name") != "$batch_sha" ]]; then
        echo "Committed trajectory checksum differs" >&2
        exit 1
    fi
    members+=(-C "$spool" "$batch_name")
fi
tar --format=ustar -cf "$spool/checkpoint.tar" -C "$checkpoint" "${members[@]}"
bytes=$(wc -c < "$spool/checkpoint.tar")
(( bytes > 0 && bytes <= 5000000000 ))
checksum=$(openssl dgst -sha256 -binary "$spool/checkpoint.tar" | openssl base64 -A)
key="$prefix/checkpoint.tar"
head_args=(--bucket "$bucket" --key "$key" --checksum-mode ENABLED)

# A lost response or retry can leave a complete immutable object behind.
# Verify the exact recorded version after a successful PUT. On ambiguity,
# accept the current version only if its checksum and length match this archive.
if timeout -k 10s 240s aws s3api put-object --bucket "$bucket" --key "$key" \
    --body "$spool/checkpoint.tar" --if-none-match '*' --server-side-encryption AES256 \
    --checksum-sha256 "$checksum" > "$spool/put.json"; then
    version=$(jq -er '.VersionId | select(length > 0 and . != "null")' "$spool/put.json")
    head_args+=(--version-id "$version")
fi
timeout -k 5s 45s aws s3api head-object "${head_args[@]}" > "$spool/head.json"
jq -e --arg checksum "$checksum" --argjson bytes "$bytes" \
    '.ChecksumSHA256 == $checksum and .ContentLength == $bytes and .ServerSideEncryption == "AES256" and (.VersionId | length > 0 and . != "null")' \
    "$spool/head.json" > /dev/null
jq --arg bucket "$bucket" --arg key "$key" --arg marker "$marker_sha" \
    --arg batch_name "$batch_name" --arg batch_sha "$batch_sha" \
    '{bucket:$bucket,key:$key,version:.VersionId,bytes:.ContentLength,sha256_base64:.ChecksumSHA256,checkpoint_marker_sha256:$marker}
     + (if $batch_name == "" then {} else {batch:{path:$batch_name,sha256:$batch_sha}} end)' \
    "$spool/head.json" > "$spool/receipt.json"
mv "$spool/receipt.json" "$receipt"
