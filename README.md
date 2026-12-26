# Signature Attestation | Computer Vision Prototype

A Flask and OpenCV prototype that compares two signature images using image preprocessing, ORB keypoints and Hamming-distance descriptor matching. It provides a visual comparison and geometric stroke estimates.

**Engineering focus:** Computer vision · Feature extraction · Image preprocessing · Flask

## How it works

```mermaid
flowchart LR
    A[Two signature image uploads] --> B[Grayscale and resize]
    B --> C[Binary threshold]
    C --> D[ORB keypoints and descriptors]
    D --> E[Brute-force Hamming matching]
    E --> F[Match-count threshold]
    C --> G[Canny edges and contours]
    F --> H[Visual comparison]
    G --> H
```

- Resizes each image to 300 × 150 pixels and applies an inverted binary threshold.
- Detects ORB keypoints, computes descriptors and compares them with a cross-checked Hamming matcher.
- Uses the number of matched descriptors as a similarity heuristic; the default threshold in the application is 100.
- Displays keypoint matches and contour overlays.
- Reports geometric estimates labeled velocity and pressure by the original interface. Static image geometry cannot measure actual signing speed or pen pressure.

## Interface

The repository includes existing screenshots:

![Signature comparison interface](imgs/Screenshot%202024-07-07%20170414.png)

[Additional result view](imgs/Screenshot%202024-07-07%20170445.png) · [Additional analysis view](imgs/Screenshot%202024-07-07%20170504.png)

## Run locally

```bash
git clone https://github.com/udaykiran1402/Signature-attestation.git
cd Signature-attestation
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS/Linux.

```bash
pip install -r requirements.txt
python app.py
```

Open the local URL printed by Flask (typically http://127.0.0.1:5000). Upload two fictional or consented sample images to inspect the matching visualization.

## Repository guide

| Path | Purpose |
|---|---|
| `app.py` | Flask routes, preprocessing, ORB matching and contour analysis |
| `templates/` | Upload and results templates |
| `static/` | Static assets and generated output location |
| `imgs/` | Existing project screenshots |
| `requirements.txt` | Python dependencies inferred from application imports |

## Limitations

This is an experimental image-comparison tool, not valid identity verification and not a certified forgery detector. There is no reproducible accuracy benchmark in the repository. It requires validation on a consented, representative dataset, threshold calibration, false-match/false-non-match analysis and handling for images without detectable descriptors.

The current prototype writes uploads and generated images locally, uses fixed result filenames and runs Flask in development/debug mode. It should not be exposed publicly with real signatures until file validation, per-request storage, access control and privacy protections are implemented.

**Repository provenance:** GitHub identifies this repository as a fork. The repository history remains intact; see the upstream and commit history when evaluating contributions.
