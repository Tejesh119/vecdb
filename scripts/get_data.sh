#!/usr/bin/env bash
set -euo pipefail

# Download SIFT1M (and optionally GloVe-100) from ann-benchmarks.com into data/.
DATA_DIR="${DATA_DIR:-data}"
SIFT_URL="http://ann-benchmarks.com/sift-128-euclidean.hdf5"
SIFT_FILE="${DATA_DIR}/sift-128-euclidean.hdf5"
SIFT_SIZE=525128288
SIFT_SHA256="dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984"

mkdir -p "${DATA_DIR}"

if [[ -f "${SIFT_FILE}" ]]; then
    actual_size=$(wc -c < "${SIFT_FILE}" | tr -d '[:space:]')
    if [[ "${actual_size}" -eq "${SIFT_SIZE}" ]]; then
        echo "SIFT1M already present (${actual_size} bytes): ${SIFT_FILE}"
    else
        echo "Existing file size mismatch (${actual_size} != ${SIFT_SIZE}), re-downloading..."
        curl -L --fail --retry 3 -o "${SIFT_FILE}" "${SIFT_URL}"
    fi
else
    echo "Downloading SIFT1M from ${SIFT_URL}..."
    curl -L --fail --retry 3 -o "${SIFT_FILE}" "${SIFT_URL}"
fi

echo "Verifying SHA256..."
if command -v sha256sum >/dev/null 2>&1; then
    actual_sha=$(sha256sum "${SIFT_FILE}" | awk '{print tolower($1)}')
else
    actual_sha=$(shasum -a 256 "${SIFT_FILE}" | awk '{print tolower($1)}')
fi

if [[ "${actual_sha}" != "${SIFT_SHA256}" ]]; then
    echo "ERROR: SHA256 mismatch! expected=${SIFT_SHA256} actual=${actual_sha}" >&2
    exit 1
fi
echo "OK: SIFT1M verified (${SIFT_SIZE} bytes, sha256=${actual_sha})"

if [[ "${1:-}" == "--glove" ]]; then
    GLOVE_URL="http://ann-benchmarks.com/glove-100-angular.hdf5"
    GLOVE_FILE="${DATA_DIR}/glove-100-angular.hdf5"
    echo "Downloading GloVe-100 from ${GLOVE_URL}..."
    curl -L --fail --retry 3 -o "${GLOVE_FILE}" "${GLOVE_URL}"
    echo "Downloaded ${GLOVE_FILE}"
fi
