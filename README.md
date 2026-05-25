# NVH DETR Spectrogram Detection

This project is for Transformer-based object detection on NVH spectrogram images. The target object is a local time-frequency abnormal region in a spectrogram.

The first implementation phase does not train a model. It prepares the data path needed before real spectrogram examples arrive:

1. Load experiment configuration.
2. Parse YOLO-style labels if provided.
3. Convert labels to COCO-style JSON for DETR training.
4. Draw boxes back onto spectrograms for visual sanity checks.
5. Verify that the DETR model backend can be imported when ML dependencies are installed.

Expected first data package after the collaborator meeting:

- 5-10 spectrogram images.
- Matching label files.
- Class names or class IDs.
- One correct overlay example.
- Dataset split information if available.

## Pre-Data Usage

See [docs/pre-data-framework-usage.md](docs/pre-data-framework-usage.md) for conversion, overlay, and DETR config smoke-check commands.
