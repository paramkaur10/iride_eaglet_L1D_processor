# Changelog

All versions of the `EAGLET2_L1D_PROC` processor. The task version stays `01.00`, so the PDGS Job Orders do not
change between processor versions.

## 01.04 (11 Dec 2026)

- **Colour residual model after the LUT**: with `<Method>` LUT, a deep-learning model built into the image refines
  the colour of the LUT. The package `models/colour_residual_eaglet2_fp32/` (model TrackC-v2, version 2.0) holds
  four networks of the same design (ResNet-18 U-Net, plain PyTorch), whose results are averaged. On the grid of
  about 10 m of the vegetation share, each reads the L1C reflectance, the colour the LUT gives it and the vegetation
  around, and predicts a small change of colour: at most a factor of about 1.6 per band, with the three factors
  multiplying to 1, so the brightness is kept. The change is interpolated to every pixel and multiplied into the LUT
  colour before saturated pixels are written white and before the display range is computed. CLASS_MODEL and
  HYBRID are unchanged. On 31 A02 scenes, each scored with networks trained without its acquisition, the colour
  error against Sentinel-2 L1C (CIELAB dE) is 7.17 against 7.27 with the LUT alone, and vegetation is shown green in
  58% of cases against 47%; 19 of the 31 scenes improve.
- **Checked like the cloud model**: the package is checked against its `SHA256SUMS` at every run, before any
  processing (a missing or altered file stops the run with exit code 255), and when the image is built. The networks
  are read one at a time, so the peak memory stays at about 2.5 GiB on products of about 100 Mpx. The model takes
  about 100 s on 2 CPUs: about 8 minutes per product in all.
- **Log and image tags**: the log names the model when it is loaded and gives, after the residual step, the size of
  the grid, the time and the range of the change. The L1D image has a new tag, `COLOUR_RESIDUAL`.
- **Docker image `ipf-ime-msi-l1d:01.04`**: the same base image and Python packages as 01.03, plus the model
  package; `docker/build_image.sh` checks both model packages and puts them in the build context.

Known limitation: the camera records some near-infrared light in all three bands, so a pixel gives three numbers for
four unknowns. Green crops and bare soil, or trees and roofs, can arrive with the same colour, and the model
recovers only part of the difference. The model was trained on the colour of the current LUT: a new LUT needs a new
model package.

## 01.03 (8 Dec 2026)

- **Colour AUX file for the A02 products**, valid from 1 Oct 2026:
  `IME___AXE1D_CLUT_20261001T000000_20990101T000000_20261204T155521____________O_001`. Its LUT is fitted on 28 A02
  products (1 Oct to 29 Nov 2026) and 52 Sentinel-2 scenes from around the world; the class model and `<Method>` are
  unchanged. Colour error against Sentinel-2 L1C (CIELAB dE): 7.6, against 11.1 as delivered, on 23 A02 scenes each
  left out of its own fit, and 7.6 against 9.6 on 8 scenes of December 2026 not used in the fit. On six test scenes,
  red is off by 3% on average against Sentinel-2, where the table of 01.02 had it off by 12%.
- **Saturated pixels found at the L1C's own clipping level**: the L1C products clip bright cloud tops at about
  DN 42900 to 44700, with the three bands at the same DN, not at 65535, so 01.02 left them pink. The processor now
  finds the clipping level in each image (the median of its brightest pixels whose three bands are at the same DN,
  when there are at least 1000 of them) and writes white every pixel with a band at 98% of that level or above.
  DN 65535 always counts. The log gives the level and the number of white pixels, and counts the bright pixels that
  still come out pink, with a warning when they are more than 0.1% of the valid pixels.
- **Less memory on large scenes**: the image is read band by band onto the cloud model's 5 m grid, the
  full-resolution cloud layers are made in strips and the colour correction in tiles, so the memory grows little
  with the size of the image. Peak memory is 2.4 to 3.4 GiB on products of 88 to 105 Mpx. A 306 Mpx scene
  (15415 x 19881 pixels), which stopped 01.02 with exit code 137 under an 8 GB memory limit, runs in 5.1 GiB and
  about 21 minutes. The log ends with the peak memory.
- **Tools and tests**: a tool to set the validity start of a colour AUX file, a tool that makes test L1C products of
  any size or clipping level, and tests that the band by band reading gives the images and cloud layers of 01.02.

Known limitation: in winter scenes, dry grass and brown forest keep a blue-grey cast where Sentinel-2 shows them
pink-brown (IME08, Mount Fuji, 5 Dec 2026).

## 01.02 (24 Nov 2026)

- **Cloud mask by Clarity**, a sensor-agnostic cloud model that reads each scene on a 5 m and a 15 m grid. The CLM
  classes and rule and the meaning of the COM are unchanged. The model package is checked against its `SHA256SUMS` at
  every run and when the image is built.
- **Saturated pixels white**: where the L1C is saturated (DN 65535 in any band), the L1D pixel is white instead of
  purple. The log gives their number, and the image's `SATURATED` tag the rule. The rest of the L1D image is
  unchanged.
- **New quicklook stretch**: each band from its own dark level, one span for the three bands, then a gamma of 1.6.
  The blue, greyish haze of the single stretch is gone. The STAC display range follows the same rule.
- **Lower memory peak**: the full-resolution image is freed before the cloud model runs (about 15% lower in tests).
- **Colour AUX file valid from 17 Oct 2026**, the first day of the A01 products its LUT was fitted on, instead of
  1 Jan 2024. Its validity stop (2099) and its tables are unchanged:
  `IME___AXE1D_CLUT_20261017T000000_20990101T000000_20261019T112255____________O_001`.
- **Docker image**: the same base image as 01.01 (pinned by digest to the copy 01.01 was built on), so the same
  system packages. The previous cloud model and the Python packages only it used are no longer installed; every
  other package keeps its 01.01 version.
- **Processing time**: about 6.5 to 9.5 minutes per product with 2 CPUs, instead of 3 to 4.
- **Repository**: all processor modules in `src/iride_eaglet_processor/`; new README, changelog, tests and tools.

Known limitation: Clarity's networks are TorchScript files, and PyTorch 2.14 warns that `torch.jit.load` is not
supported on Python 3.14. With the image's pinned versions they load and run as they should, and every image build
runs them once, so a break would stop the build, not a PDGS run. A later Clarity package will use `torch.export`.

## 01.01 (20 Oct 2026)

- **Colour AUX file as PDGS gives it**: the processor reads the file zipped (`<ID>.zip` holding `<ID>/<ID>.xml` and
  its `<ID>/<ID>.hdr`), and checks it before anything else. 01.00 read only the bare XML, and its first PDGS run with
  an AUX file in the Job Order stopped with exit code 255.
- **Cloud rule**: a pixel is cloud when its cloud confidence (thick plus thin cloud) is at least 0.5. Before, each
  pixel took the most likely of the four classes, which left clear the clouds whose probability was split between
  thick and thin (clear 0.4, thick 0.3, thin 0.3 is 0.6 cloud).
- **A01 LUT built in**: fitted on seven A01 products with the corrected calibration coefficients (17 and
  18 Oct 2026). The first A01 products (13 to 15 Oct) had calibration problems and were not used.

## 01.00 (Oct 2026)

First version for the PDGS:

- the L1D product: the L1C layout, the colour-corrected image in `IMG_DATA`, the cloud mask and cloud confidence in
  `AUX_DATA`; the product name with the environment and processing baseline of the Job Order;
- the XML header of the L1D template; the colour AUX file named in `AUXILIARY_FILE` and kept out of `AUX_DATA`;
- the STAC L1D identity agreed for the marketplace;
- the quicklooks: the PNG transparent where there is no data, placed by the KML;
- the Docker image built as PDGS built the previous Eaglet-2 processor; 2 CPUs.
