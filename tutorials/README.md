# Inspect one field from acquisition to export

Start from the [Windows installation](../software/iris-fusion/README.md). You need a movie or several same-size PNG images and a writable local output folder. The [synthetic example](../examples/README.md) supplies a repeatable first capture.

## 1. Acquire one field

Use your IR imaging setup to record the same chip field through several lighting conditions. Keep magnification, focus and camera position fixed. Include recognizable structure across the field. Retain the original files and record the specimen identity, orientation, acquisition settings and any cropping or conversion outside IRIS.

IRIS Fusion reads completed captures. For PNGs, use equal-sized 8-bit grayscale or RGB images without alpha. If using numbered capture folders, each immediate subfolder should start with four digits and an underscore, such as `0003_capture`. The automatic mode uses the greatest prefix and reads the PNGs directly inside that subfolder. Finish writing the files first. Manual selection is simpler for the first run. [Optical method and references](../docs/daric-chip-overview.md)

## 2. Process the capture

1. Open the application and choose **PNG images…** or **Movie…**. Confirm that **Source preview** shows the intended field.
2. Choose a short, writable **Output folder…**. Open **Settings**, choose **Full package (ZIP)** and save. Minimum mode is intended for lighter image review.
3. Select **Analyze & Fuse**. Review the run status and any request for operator review. If the recording contains several fields or too little texture, isolate a single stable field and repeat. Record any manual overrides.
4. Examine the reference, consensus and best-region images. Click a feature in a primary image and look up its source with the inspector. Check validity and nearby source-region boundaries before interpreting it.

## 3. Compare the views

Open **Processed fusion** and select **Noise & Seam Cleanup**, **Contrast & Sharpen** or **Contrast & Deblur**. The screenshot shows the actual cleanup view on the synthetic capture. Hold the comparison button to see the underlying composite. A feature that appears only after sharpening calls for a check against the original samples.

![Processed fusion tab showing Noise & Seam Cleanup, source-boundary controls and a synthetic field](../assets/screenshots/processed-fusion.png)

## 4. Compare with the prepared layout

Verify and extract the [Daric reference](../gds/README.md). In **GDS overlay**, select **Open prepared layout…** and open the extracted `processed-gds` folder. Select a scan image and layer. Use **Fit field** to see their extents. **Auto align (coarse)** can suggest a starting placement.

Check several distinctive boundaries across the field. Adjust translation, rotation, scale or flip if warranted by specimen orientation. Record the layer, placement and the landmarks used. Ambiguous matches may leave the existing placement in place. The synthetic example has no physical correspondence to Daric; it can demonstrate the controls but cannot validate placement accuracy.

## 5. Verify, reopen and report

With a full package, check a primary pixel in a region of interest and one near a seam. Record the product, output coordinate, source identity and source coordinate. Compare appearances under different illumination. Keep observations of contrast changes separate from claims about structure.

Use **Open past result…** to reopen the ZIP. Load the same reference separately for comparison. To repeat the original-source verification from the command line, extract the full ZIP and pass its inner `IRIS` run folder to `iris-cli verify --run` with `--scope original`. The final status and failed-check list indicate whether reconstruction succeeded. [CLI walkthrough](../examples/README.md)

Retain the software commit, input and reference checksums, settings, archive and report. In a report, identify the visible agreement or discrepancy, its location, alternative explanations and any unresolved uncertainty. Review the original imagery, filenames and metadata included in an archive before sharing it.
