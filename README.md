# Eaglet-2 L1D Processor

The **EAGLET2_L1D** processor of the IRIDE ground segment (PDGS) turns an Eaglet-2 **L1C RGB3** product into an
**L1D** product:

- the **L1D image**: true-colour RGB, colour-corrected towards Sentinel-2 L1C, as a Cloud Optimized GeoTIFF;
- a **cloud and cloud-shadow mask** (CLM) and its **cloud confidence** (COM), from **Clarity**, a
  sensor-agnostic cloud model;
- new **quicklooks**, **XML** and **STAC** for the L1D product.

It runs in the PDGS as a Docker image: one Job Order in, one L1D product out, on CPU only and offline. Its
interfaces (Task Table, Job Order, log format, exit codes and Docker image) follow the IRIDE PDGS documentation for
processors.

| | |
|---|---|
| Processor | `EAGLET2_L1D_PROC`, version **01.04** (task `EAGLET2_L1D`, version 01.00) |
| Input | L1C RGB3 product (`1CSP__RGB3`); optionally a colour AUX file (`AXE1D_CLUT`) |
| Output | L1D product (`1DSP__RGB3`), next to the input |
| Docker image | `ipf-ime-msi-l1d:01.04` (Python 3.14, Debian trixie) |
| Resources | 2 CPU threads, no GPU, no network; about 8 minutes per product |

![Syracuse, IME04, 17 Oct 2026, through processor 01.02](docs/images/l1d_IME04_20261017T093952.jpg)

Syracuse, Sicily. From left: the L1C as delivered, Sentinel-2 L1C of the same place a few days apart, the L1D, its
cloud mask and its cloud confidence, each drawn like the L1D quicklook. Five more products are under
[Examples](#examples).

## Documentation

| Document | Content |
|---|---|
| [Interface Control Document](docs/EAGLET2_L1D_ICD.pdf) ([Word](docs/EAGLET2_L1D_ICD.docx)) | every interface with the PDGS: Docker image, Task Table, Job Order, inputs, the L1D product, log and exit codes |
| [User Manual](docs/EAGLET2_L1D_User_Manual.pdf) ([Word](docs/EAGLET2_L1D_User_Manual.docx)) | installation, operation, using the L1D product, the auxiliary file configuration tool, troubleshooting and limitations |

Both cover version 01.04 and follow the IRIDE PDGS documentation for processors.

## Contents

- [Documentation](#documentation)
- [How it works](#how-it-works)
- [Running the processor](#running-the-processor)
- [The L1D product](#the-l1d-product)
- [Cloud mask](#cloud-mask)
- [Colour correction](#colour-correction)
- [Examples](#examples)
- [Installation](#installation)
- [Docker image](#docker-image)
- [Tests](#tests)
- [Repository layout](#repository-layout)
- [Version history](#version-history)
- [Project](#project)

## How it works

```mermaid
flowchart TD
    JO[/"Job Order, from PDGS"/] --> READ
    subgraph RUN["process_l1c.py"]
        READ["read the Job Order:<br/>the L1C product and,<br/>if given, a colour AUX file"]
        READ --> AUX["read and check the colour AUX file<br/>(the Job Order's, or the built-in one in aux/)"]
        AUX --> UNZIP["<b>unzip</b> the L1C product"]
        UNZIP --> CAL["<b>read + calibrate</b><br/>DN to reflectance with the<br/>GAIN / OFFSET of the product XML"]
        CAL --> CLOUD["<b>cloud mask</b><br/>Clarity on 5 m and 15 m grids:<br/>CLM and COM"]
        CLOUD --> COLOUR["<b>colour correction</b><br/>LUT, CLASS_MODEL or HYBRID,<br/>as the AUX file selects;<br/>after the LUT, the colour residual model"]
        COLOUR --> COG["<b>COG writing</b><br/>the L1D image, in place<br/>of the L1C image"]
        COG --> QLK["<b>quicklooks</b><br/>PNG and JPEG from the L1D image"]
        QLK --> META["<b>metadata</b><br/>XML and STAC of the L1D product"]
        META --> REN["<b>rename + checksums</b><br/>files renamed to the L1D product ID"]
        REN --> ZIP["<b>zip</b> the L1D product"]
    end
    ZIP --> OK(["exit 0"])
    RUN -.->|any error| KO(["exit 255"])
```

The steps in bold are timed in the log (`Processing times`).

## Running the processor

```bash
python process_l1c.py <absolute path to the Job Order>
```

In the PDGS the processor runs inside its Docker image, started by the PDGS wrapper script:

```bash
docker run --user 1100:600 --cpus 2 -v <WD>:<WD>:rw -w <WD> \
    ipf-ime-msi-l1d:01.04 EAGLET2_L1D <WD>/JobOrder.<id>.xml
```

- **Inputs** come only from the Job Order: the L1C product zip, the logging level, the environment and processing
  baseline of the output name, and optionally a colour AUX file. The working directory is never scanned.
- **Output**: `<NEW_ID>.zip` next to the input zip, announced in the log as `OUTPUT_READY: <NEW_ID>.zip`. The input
  product is never modified.
- **Log**: one line per message in the PDGS format, on stdout (debug, info, progress) and stderr (warning, error).
  At the end it gives the time of each step.
- **Resources**: at most 2 CPU threads (`Number_of_CPUs` of `task_table.xml`) on any machine, no GPU, no network.
  The processor writes only in the working directory; its temporary files go to a scratch folder there, removed at
  the end.

| Exit code | Meaning |
|---|---|
| `0` | done |
| `255` | failure, including an unusable colour AUX file, a missing or altered model package, and any error the processor does not catch itself |

## The L1D product

`<NEW_ID>` is the L1C product ID with `1CSP` changed to `1DSP`, the generation time set to the time of the run, and
the environment and processing baseline (the last two parts, e.g. `O_A01`) taken from the Job Order (`Environment`,
`Processing_Baseline_1DSP__RGB3`). The product keeps the L1C layout, with every file renamed to `<NEW_ID>`:

| File | Content |
|---|---|
| `IMG_DATA/<NEW_ID>.tif` | **the L1D image**, in place of the L1C image: colour-corrected RGB, Cloud Optimized GeoTIFF (LZW, 512 x 512 tiles, internal overviews), uint16 = reflectance x 10000 + 1000 (the Sentinel-2 L1C convention), 0 = no data |
| `AUX_DATA/<NEW_ID>.CLM.tif` | cloud mask, uint8: 0 no data, 1 clear, 2 thick cloud, 3 thin cloud, 4 cloud shadow |
| `AUX_DATA/<NEW_ID>.COM.tif` | cloud confidence: the probability of thick plus thin cloud, uint16, x 10000 |
| `AUX_DATA/<NEW_ID>.CLM.json` | the CLM class legend |
| `<NEW_ID>.json` | STAC item: L1D identity (`IME-1DSP-RGB3`, `processing:level` L1D, `processing:lineage` the L1C, `processing:software` the processor version), `eo:cloud_cover`, the `clm`, `com` and `clm_aux` assets, the `rgb` asset describing the L1D image and its display range, the previews, checksums and sizes |
| `<NEW_ID>.xml` | the L1C XML with the L1D header (`PRODUCT_ID`, `PROCESSING_LEVEL`, `GENERATION_TIME`, `AUXILIARY_FILE`, `INPUT_PRODUCTS`, `Processor_Version`), the `Rescaling_Factors` of the L1D image and its SHA-256 |
| `PREVIEW/<NEW_ID>.QLK.*` | PNG (transparent where there is no data) and JPEG drawn from the L1D image, with the names, formats and sizes of the L1C previews; the KML places the PNG |

The quicklooks use the display range of the STAC item: each band starts at its own dark level, which takes away the
haze of top-of-atmosphere colour, the three bands share one span, which keeps the colours of the correction, and a
gamma of 1.6 brightens the result.

## Cloud mask

**Clarity** reads the scene in reflectance, on a 5 m grid, in tiles of 240 x 240 pixels every 120 pixels, blended so
that no tile edge shows; then again on a 15 m grid, which finds wide haze and overcast, and averages the two readings.
It gives four probabilities per pixel: clear, thin cloud, thick cloud and cloud shadow. The processor turns them into
its two layers at full resolution:

- **CLM**: a pixel is cloud when its cloud confidence is at least 0.5, thick or thin by whichever of the two is more
  likely; any other pixel is cloud shadow when shadow is more likely than clear, clear otherwise. So the cloud of the
  CLM is exactly COM >= 5000, and `eo:cloud_cover` is its share of the valid pixels.
- **COM**: the probability of thick plus thin cloud.

The model is a package of two TorchScript networks (float32), read from `models/clarity_eaglet2_fp32/` and checked
against the package's `SHA256SUMS` at every run (see [`models/README.md`](models/README.md)).

## Colour correction

Eaglet-2 band 1 picks up about 40% near-infrared, so vegetation looks purple. The colour step brings the colours
towards Sentinel-2 L1C. It runs at full resolution, tile by tile, on reflectance = DN x GAIN + OFFSET, with GAIN and
OFFSET from the `Rescaling_Factors` of the L1C product XML.

| `<Method>` | What it does | Brightness |
|---|---|---|
| `LUT` | a colour balance, then a look-up table on ln(b1/b2), ln(b3/b2) and the share of vegetation in the ~70 m around each pixel; one table for the whole constellation; then the colour residual model | as delivered |
| `CLASS_MODEL` | the class model: water, vegetation and built-up weights from Gaussian mixtures on the RGB triplet, one transform per class | close to Sentinel-2 |
| `HYBRID` | the class model where it sees vegetation or water inside its training range, the LUT elsewhere | as delivered |

**Saturated pixels.** Where the L1C is saturated (the bright cores of clouds), the bands' gains turn the same
clipped value into different reflectances, which shows as pink or purple. The L1C clips below DN 65535, at about
DN 42900 to 44700, with the three bands at the same DN. The processor finds this clipping level in each image, from
its brightest pixels whose three bands are at the same DN, and writes white every pixel with a band at 98% of that
level or above, or at DN 65535: its three bands at the highest of its reflectances. The log gives the level and the
number of such pixels.

**Configuration.** Everything the colour step uses is in one colour AUX file (`AXE1D_CLUT`, Earth Explorer XML):
the LUT, the class model and `<Method>`, which selects one. The processor carries its own in [`aux/`](aux/),
`IME___AXE1D_CLUT_20261001T000000_20990101T000000_20261204T155521____________O_001`, valid from 1 Oct 2026. A
colour AUX file given in the Job Order overrides it, bare or zipped as PDGS archives AUX files, so a new LUT reaches
operations without a new Docker image. The tables and the class model are protected by SHA-256 checksums; the file
used is named in the log, in the image's tags, in the XML's `AUXILIARY_FILE` and in the STAC.

The built-in LUT was fitted on 28 A02 products of 1 Oct to 29 Nov 2026 and 52 Sentinel-2 scenes from around the
world. Its colour error against Sentinel-2 L1C (CIELAB dE, lower is better):

| | 23 A02 scenes of Oct and Nov 2026, each left out of the fit | 8 A02 scenes of Dec 2026, not in the fit |
|---|---|---|
| as delivered | 11.1 | 9.6 |
| **A02 LUT (built in)** | **7.6** | **7.6** |

**Colour residual model** (from 01.04). After the LUT, a deep-learning model refines the colour. The package
`models/colour_residual_eaglet2_fp32/` (TrackC-v2) holds four networks of the same design (ResNet-18 U-Net), read one
at a time, whose results are averaged. On a grid of about 10 m, each reads the L1C reflectance, the colour of the LUT
and the vegetation around, and predicts a small change of colour that keeps the brightness. It is checked against its
`SHA256SUMS` at every run, like the cloud model (see [`models/README.md`](models/README.md)), and named in the log
and in the image's `COLOUR_RESIDUAL` tag. On 31 A02 scenes, each scored with networks trained without its
acquisition:

| | colour error (dE) | vegetation shown green |
|---|---|---|
| A02 LUT alone | 7.27 | 47% |
| **A02 LUT and residual model (01.04)** | **7.17** | **58%** |

The gain is limited by the camera: every band records some near-infrared light, so a pixel gives three numbers for
four unknowns, and green crops and bare soil, or trees and roofs, can arrive with the same colour. The model was
trained on the colour of the current LUT, so a new LUT needs a new model package.

The earlier A01 LUT of versions 01.01 and 01.02 is shown product by product with Sentinel-2 in
[`docs/colour_lut.md`](docs/colour_lut.md). The LUT is fitted offline with the tools in [`tools/`](tools/README.md).

## Examples

Five more products of October 2026 through processor 01.02, drawn as the picture at the top
([`tools/readme_figure.py`](tools/readme_figure.py)).

New Orleans, Louisiana:

![New Orleans, IME03, 17 Oct 2026, through processor 01.02](docs/images/l1d_IME03_20261017T164428.jpg)

Bakshi Ka Talab, Uttar Pradesh:

![Bakshi Ka Talab, IME01, 18 Oct 2026, through processor 01.02](docs/images/l1d_IME01_20261018T052237.jpg)

Cliffside Park, New Jersey, across the Hudson from New York; the dark water of the river takes a purple cast:

![Cliffside Park, IME03, 19 Oct 2026, through processor 01.02](docs/images/l1d_IME03_20261019T160108.jpg)

North coast of Sicily, overcast:

![North coast of Sicily, IME07, 20 Oct 2026, through processor 01.02](docs/images/l1d_IME07_20261020T100518.jpg)

Southern Tyrrhenian Sea, almost all cloud; the brightest cloud tops are pink already in the L1C, which clips them
below DN 65535 (from version 01.03 they are white):

![Southern Tyrrhenian Sea, IME06, 21 Oct 2026, through processor 01.02](docs/images/l1d_IME06_20261021T093605.jpg)

## Installation

Python 3.10 or newer:

```bash
pip install -r requirements.txt
cd models && unzip clarity_eaglet2_fp32_20261124.zip    # the cloud model package, see models/README.md
# and the colour residual model package in models/colour_residual_eaglet2_fp32/
```

The two model packages are not in this repository; the processor stops with exit code 255 without them.

## Docker image

The image follows the PDGS build of the previous Eaglet-2 processor: the same production base image, user
(`opiride`, 1100:600), virtual environment and folders. The base image, `python:3.14.8-slim-trixie`, is pinned by
digest to the copy 01.01 was built on, so its system libraries match 01.01's.
`EAGLET2_L1D`, the entry point, runs `process_l1c.py`. Nothing is downloaded at run time.

On a machine with Docker and internet, with both model packages in `models/`:

```bash
docker/build_image.sh                                 # builds ipf-ime-msi-l1d:<version of task_table.xml>
docker/test_image.sh <L1C zip> [<reference L1D zip>]  # runs it as PDGS does and checks the result
docker/build_image.sh --save                          # dist/IPF-IME-MSI-L1D-<version>.tar.gz and its SHA-256
```

- `build_image.sh` makes the build context in `dist/build/` (the repository as a zip, the pinned package list
  [`docker/Eaglet-2-L1D-requirements-trixie.txt`](docker/Eaglet-2-L1D-requirements-trixie.txt) and the two model
  packages), builds the image and checks in it, as user 1100 and offline, that the processor imports, the cloud
  model runs and the colour residual model loads. It also writes the image's package list to `dist/`.
- `test_image.sh` runs the image as user 1100:600 with only the working directory mounted and the Task Table's
  CPUs, and stricter than PDGS: with no network and a read-only file system. It checks the exit code, the log, the
  output's name, owner and content, the XML and the STAC and, given a reference L1D of the same product, that the
  L1D image has the same pixels.

## Tests

```bash
python -m pytest tests/
```

## Repository layout

```
process_l1c.py              the processor (entry point)
task_table.xml              the processor's Task Table for PDGS
requirements.txt            Python packages (the image pins them in docker/)
aux/                        the built-in colour AUX file
models/README.md            where the two model packages go (not in git)
src/iride_eaglet_processor/
    job_order.py            Job Order
    pdgs_logger.py          PDGS log format
    product_naming.py       L1C -> L1D product ID, renaming
    raster_reader.py        reads the product
    calibration.py          GAIN / OFFSET of the product XML; L1D values into the XML
    footprint.py            valid pixels
    resampling.py           to and from the cloud model's grid
    inference.py            the cloud model (Clarity), checked against its SHA256SUMS
    masks.py                CLM and COM
    stats.py                cloud statistics
    colour_correction.py    LUT, class model, hybrid; the L1D image (COG)
    colour_residual.py      the colour residual model after the LUT, checked against its SHA256SUMS
    previews.py             quicklooks from the L1D image
    product_xml.py          L1D header of the product XML
    metadata.py             STAC item of the L1D product
docker/                     the Docker image: Dockerfile, pinned packages, build and test scripts
tests/                      unit and product tests (pytest)
tools/                      offline tools: LUT fitting, comparisons and panels (tools/README.md)
docs/                       the ICD and the User Manual, pictures, the LUT examples and the VH-RODA poster
```

`docs/`, `tools/` and `tests/` are left out of `git archive` (`.gitattributes`), so they are not in the Docker build
context.

## Version history

| Version | Date | Changes |
|---|---|---|
| 01.04 | 11 Dec 2026 | colour residual model after the LUT (4 networks, checked against its SHA256SUMS); `COLOUR_RESIDUAL` image tag |
| 01.03 | 8 Dec 2026 | colour AUX file for the A02 products, valid from 1 Oct 2026; saturated pixels found at the L1C's own clipping level; less memory on large scenes |
| 01.02 | 24 Nov 2026 | cloud mask by Clarity; saturated pixels white; new quicklook stretch; lower memory peak; built-in colour AUX file valid from 17 Oct 2026 |
| 01.01 | 20 Oct 2026 | reads the colour AUX file as PDGS gives it (zipped) and checks it first; cloud where the cloud confidence is at least 0.5; the A01 LUT built in |
| 01.00 | Oct 2026 | first version for PDGS |

Details in [`CHANGELOG.md`](CHANGELOG.md).

## Project

- Project supervisor: Enrico Cadau (ESA ESRIN), author of the class model of the colour correction.
- PDGS integration: Claudio Nasuti (Exprivia).
- The processor and Clarity are developed by Parampuneet Kaur Thind.

The LUT is fitted on Copernicus Sentinel-2 data.
