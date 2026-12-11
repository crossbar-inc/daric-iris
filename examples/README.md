# Reproduce a five-image inspection

This example generates a textured rectangle with known translations, modest exposure changes and noise. It exercises PNG ingestion, registration, primary pixel provenance, creation of processed views and full evidence export. All five inputs are synthetic. Daric's layout has no geometric relationship to this pattern.

## Run the example

After [installing from source](../software/iris-fusion/README.md), open PowerShell in `software/iris-fusion`. Use a **new** local directory on each run. The generator refuses to overwrite a capture.

```powershell
$demo = Join-Path $env:TEMP ('iris-demo-' + [guid]::NewGuid().ToString('N').Substring(0,8))
uv run python ../../examples/make_capture.py "$demo/capture"
$frames = (Get-ChildItem "$demo/capture/*.png").FullName
uv run iris-cli analyze --images @frames --output "$demo/runs"
$run = (Get-ChildItem "$demo/runs" -Directory).FullName
uv run iris-cli verify --run $run --scope original
uv run iris-cli export --run $run --zip "$demo/inspection.zip" --mode full
```

The output includes five ordered input PNGs, a run folder and a full ZIP. Open `images/consensus_source.png` and `images/best_region_source.png` inside the run. The three standard processed images live in `views/`. Open `inspection.zip` with **Open past result…** to look up pixels interactively. The [tutorial screenshot](../assets/screenshots/processed-fusion.png) shows the example's processed result in the application.

## What to check

On the Windows 0.1.11 import check, original-scope verification reproduced all five selected PNGs. It checked 669,256 valid pixels in each of the reference, consensus and best-region products. All three reported zero source mismatches and zero coordinate failures. The full ZIP passed the exporter's integrity checks.

A different decoder or numerical environment may produce a different result. Record `iris-cli version` and retain the run's manifest. The output directory name and ZIP checksum may change across runs. For a useful independent comparison, check the input sequence, verification status, pixel counts and the primary images.

To exercise the layout viewer, follow the [GDS loading instructions](../gds/README.md). With this unrelated example, a retained placement or a coincidental visual overlap has no physical significance.
