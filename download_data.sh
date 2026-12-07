#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

folder=Main_Dataset/Classification_datasets/GS-BRCA/Original
base="https://huggingface.co/datasets/AIBIC/MLOmics/resolve/main/$folder"
output_dir=data/original
mkdir -p "$output_dir"
tmp=$(mktemp -d "$output_dir/.download.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

for name in BRCA_label_num.csv BRCA_miRNA.csv BRCA_mRNA.csv BRCA_Methy.csv BRCA_CNV.csv; do
    pointer="$folder/$name"
    destination="$output_dir/$name"
    expected=$(sed -n 's/^oid sha256://p' "$pointer")
    if [[ ! $expected =~ ^[0-9a-f]{64}$ ]]; then
        echo "Missing LFS checksum in $pointer" >&2
        exit 1
    fi
    if [[ -f "$destination" ]]; then
        if printf '%s  %s\n' "$expected" "$destination" | sha256sum --status -c; then
            echo "Already verified: $destination"
            continue
        fi
        if ! cmp -s "$pointer" "$destination"; then
            echo "Unexpected contents in $destination. Keeping the existing file." >&2
            exit 1
        fi
    fi
    curl --fail --location --retry 3 --connect-timeout 15 --output "$tmp/$name" "$base/$name"
    printf '%s  %s\n' "$expected" "$tmp/$name" | sha256sum -c
    mv -- "$tmp/$name" "$destination"
done
