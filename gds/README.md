# Daric processed layout reference

[daric-gds.zip](daric-gds.zip) contains the prepared reference that IRIS Fusion opens in **GDS overlay**. It describes the area coverage of selected layout polygons on a fixed raster. Use its masks to compare the shapes and relative positions of regions visible in a scan. The original semiconductor design, raw GDSII hierarchy and netlist are outside this package.

| Property | Value from the supplied package |
| --- | --- |
| Cell; layer/datatype pairs | `DARIC`; `31/0` and `32/0` |
| Requested extent, in design µm | x = 0…4750, y = 0…4420 |
| Raster | 2,375 columns × 2,210 rows; 2 µm pitch; 0.001 µm per database unit |
| Pixel centers | Column `c`, row `r`, both zero-based: x = 2c + 1 µm, y = 4419 − 2r µm. Rows run top to bottom. |
| Preparation | `iris.klayout-region-area.v2`; KLayout 0.30.9 and GDSTK 1.0.1 |
| Identity | `iris.offline-gds-reference.v1`; identity digest `35aa17d07e7f6bab8fb00b5acfee8b793601ec57b452e86fd91f99102b924fc2` |
| Physical revision | Unspecified in the package. Confirm the specimen and its revision before making a comparison. |

The extracted folder contains `identity.json`, `manifest.json`, two layer PNGs, `combined.png`, and 1,330 tile folders. Each tile has three masks and a JSON record. The manifest records an exhaustive asset/grid check and 554,025 area samples, with a shared KLayout parser. The grid spacing describes the raster sampling interval. The optical resolution and the accuracy of an overlay depend on your acquisition and placement.

## Verify, extract and load

From the **repository root** in PowerShell, choose a new local destination. This example uses the current user's temporary directory.

```powershell
$archive = Resolve-Path gds/daric-gds.zip
$expected = ((Get-Content gds/SHA256SUMS) -split '\s+')[0]
if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne $expected) {
    throw 'Daric reference checksum mismatch'
}
$destination = Join-Path $env:TEMP 'daric-reference'
Expand-Archive -LiteralPath $archive -DestinationPath $destination
```

In **GDS overlay → Open prepared layout…**, select `processed-gds` inside that destination. Choose a layer or the combined view. IRIS Fusion 0.1.11 reopens the manifest, checks the tile ledger and reconstructed assets, and loads three masks. **Prepare raw GDS…** is a separate workflow for a raw design file.

The ZIP is 24,633,717 bytes, expands to 70,304,088 bytes of file content, and is stored directly in Git. Its [SHA-256 checksum](SHA256SUMS) covers the supplied ZIP byte for byte. This is the first reference package in this repository's Git history. Layer names beyond the numeric pairs and supported chip revisions await owner confirmation.

## Usage terms

The MIT license covers IRIS Fusion software. Public redistribution terms for the Daric layout data have not been specified. Obtain permission from the rights holder before redistributing the reference ZIP, its masks or its tiles.
