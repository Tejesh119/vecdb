param(
    [string]$DataDir = "data",
    [switch]$Glove
)

$ErrorActionPreference = "Stop"

$SiftUrl = "http://ann-benchmarks.com/sift-128-euclidean.hdf5"
$SiftFile = Join-Path $DataDir "sift-128-euclidean.hdf5"
$ExpectedSize = 525128288
$ExpectedSha256 = "DD6F0A6ED6B7EBB8934680F861A33ED01FF33991EAEE4FD60914D854A0CA5984"

New-Item -ItemType Directory -Force -Path $DataDir | Out-Null

$needsDownload = $true
if (Test-Path $SiftFile) {
    $actualSize = (Get-Item $SiftFile).Length
    if ($actualSize -eq $ExpectedSize) {
        Write-Host "SIFT1M already present ($actualSize bytes): $SiftFile"
        $needsDownload = $false
    } else {
        Write-Host "Existing file size mismatch ($actualSize != $ExpectedSize); re-downloading..."
    }
}

if ($needsDownload) {
    Write-Host "Downloading SIFT1M from $SiftUrl..."
    curl.exe -L --fail --retry 3 -o $SiftFile $SiftUrl
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$actualSize = (Get-Item $SiftFile).Length
if ($actualSize -ne $ExpectedSize) {
    throw "Size mismatch: expected $ExpectedSize, got $actualSize"
}

Write-Host "Verifying SHA256..."
$actualSha = (Get-FileHash $SiftFile -Algorithm SHA256).Hash.ToUpperInvariant()
if ($actualSha -ne $ExpectedSha256) {
    throw "SHA256 mismatch: expected $ExpectedSha256, got $actualSha"
}
Write-Host "OK: SIFT1M verified ($actualSize bytes, sha256=$actualSha)"

if ($Glove) {
    $GloveUrl = "http://ann-benchmarks.com/glove-100-angular.hdf5"
    $GloveFile = Join-Path $DataDir "glove-100-angular.hdf5"
    Write-Host "Downloading GloVe-100 from $GloveUrl..."
    curl.exe -L --fail --retry 3 -o $GloveFile $GloveUrl
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "Downloaded $GloveFile"
}
