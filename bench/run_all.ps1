$ErrorActionPreference = "Stop"

$cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
if ((Test-Path $cargoBin) -and ($env:Path -notlike "*$cargoBin*")) {
    $env:Path = "$cargoBin;$env:Path"
}

$env:RUSTFLAGS = "-C target-cpu=native"
cargo build --release --bin vecdb-bench-cli --bin validate-gt -p vecdb-server
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

.\scripts\get_data.ps1
if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& "bench\.venv\Scripts\python.exe" "bench\python\env_check.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& "bench\.venv\Scripts\python.exe" "bench\python\dataset.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

.\target\release\validate-gt.exe --mode validate --dir data\sift1m --sample 50 --k 10
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

.\target\release\validate-gt.exe --mode compute --dir data\sift100k --k 10
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& "bench\.venv\Scripts\python.exe" "bench\python\run_level_a.py" --data-dir data\sift100k --dataset sift100k --threads 1 --repeats 3 --reset-csv
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& "bench\.venv\Scripts\python.exe" "bench\python\run_sift1m.py" --data-dir data\sift100k --dataset sift100k --threads-list 6,16 --repeats 3 --cooldown-s 15
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& "bench\.venv\Scripts\python.exe" "bench\python\run_sift1m.py" --data-dir data\sift1m --dataset sift1m --threads-list 1,6,16 --repeats 3 --cooldown-s 60
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& "bench\.venv\Scripts\python.exe" "bench\python\run_level_b.py" --data-dir data\sift100k --max-n 20000 --duration 5
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& "bench\.venv\Scripts\python.exe" "bench\python\plot.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
