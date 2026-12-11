# From a capture to an inspection claim

A useful inspection record answers two questions separately. Which acquired sample produced a visible pixel? How well does the optical structure around that pixel agree with the design reference?

```mermaid
flowchart LR
    A[One field under several lighting conditions] --> B[Decode and register]
    B --> C[Primary images and source maps]
    C --> D[Verify against decoded sources]
    C --> E[Processed viewing aids]
    G[Prepared layout masks] --> F[Inspect placement and landmarks]
    E --> F
    C --> F
```

## How the primary images are made

The decoder produces canonical 8-bit grayscale rasters. IRIS assesses usable frames, chooses a reference and estimates translations to its grid. It applies integer offsets when copying primary samples. Local texture and consistency between frames give additional evidence for alignment. Repetitive patterns, lighting-dependent apparent edges and low-texture areas can leave offsets uncertain. A successful sample lookup can coexist with an incorrect registration.

| View | How to read it |
| --- | --- |
| Reference | A source image in the run's output field. Use it as a fixed point of comparison. |
| Consensus | Chooses an observed median among eligible samples at each location. An even sample count uses the lower observed median. A feature visible under only one lighting condition can disappear here. |
| Best-region composite | Selects source regions to show locally useful detail. Look at the source map where a line crosses a boundary. Adjacent regions may come from different exposures. |
| Processed fusion | Noise cleanup, harmonization, contrast, sharpening or deblurring can average samples, change intensities or introduce ringing. Use these views to locate candidate features, then examine the primary pixels and original inputs. |

For a valid primary pixel the maps identify a decoded source and its coordinate. An invalid location has no such source claim. A full run records source identities and hashes, registration, validity and decisions. Canonical verification checks stored sources, maps and reconstruction. Original-source verification additionally decodes the original movie or PNG inputs and compares the selected rasters. A verification failure, partial result or unresolved warning belongs in the report.

## Layout comparison

The reference and scan have independent coordinate systems. Open a prepared reference alongside the run, select a layer, estimate placement and inspect landmarks in multiple parts of the field. Coarse auto-alignment may keep the previous placement when the match is ambiguous. Record orientation, scale, position, reference identity, scan and view with the observation. The placement and processed views are review aids. Primary pixel provenance continues to refer to the acquired scan.

For example, if a straight edge occurs in the processed view but coincides with a source seam, inspect both contributing originals before describing it as a chip boundary. If only one corner agrees after fitting the layout, report the placement uncertainty. [Practical inspection](../tutorials/README.md) · [Limits on conclusions](limitations.md)
