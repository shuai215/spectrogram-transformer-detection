# NVH DETR Spectrogram Detection: Data Intake Meeting Design

Date: 2026-05-25
Meeting target date: 2026-05-28
Project workspace: `E:\NVH_detection`

## 1. Project Context

This project will use a Transformer-based object detector, most likely DETR or Deformable DETR, to detect abnormal NVH regions in spectrogram images. The collaborator's current work uses YOLO, but this project is not a YOLO implementation. YOLO is relevant only because its existing data, labels, splits, and evaluation setup may define the baseline and the annotation system that the DETR pipeline should connect to.

The expected detection target is a local time-frequency abnormal region in a spectrogram. Each bounding box should represent a patch with a meaningful time span and frequency span, not only a full-height time interval.

## 2. Meeting Goal

The goal of the 2026-05-28 meeting is to obtain the minimum information package needed to start a DETR-style spectrogram detection pipeline after the meeting.

The meeting should answer:

- What spectrogram images are available?
- What labels already exist or still need to be created?
- What exactly does one bounding box mean?
- Which class names should be used?
- Can existing YOLO labels be converted into COCO-style annotations for DETR?
- What train, validation, and test split should be used for fair comparison?
- What files should be transferred immediately after the meeting?

## 3. Recommended Meeting Structure

Use a "data handover checklist" structure. The discussion should stay focused on receiving enough concrete material to start the Transformer project. Detailed YOLO hyperparameters are secondary unless they affect data compatibility or fair comparison.

Recommended order:

1. Confirm the detection task definition.
2. Confirm the spectrogram image data.
3. Confirm label format and class definitions.
4. Confirm split and evaluation expectations.
5. Confirm whether labeling help is needed.
6. Request a small example package for immediate validation.

## 4. Questions To Ask

### 4.1 Task Definition

- What physical NVH phenomenon should each detection box represent?
- Does one box represent a local time-frequency abnormal region?
- Can boxes overlap?
- Can one spectrogram contain multiple events?
- Can a single event have multiple disconnected regions?
- Are there negative spectrograms with no abnormal regions?

### 4.2 Spectrogram Images

- Are spectrogram images already generated?
- What image format is used, such as PNG, JPG, or TIFF?
- Are all images the same resolution?
- Are the spectrogram generation parameters fixed across the dataset?
- What do the x-axis and y-axis represent exactly?
- Is the y-axis linear frequency, log frequency, mel scale, or another scale?
- Are axes, colorbars, labels, or margins included in the image, or is the image only the spectrogram content?
- Is the color map fixed?
- Are spectrogram values normalized before saving?
- How many total images are available?

### 4.3 Labels

- Are labels already available?
- If labels exist, are they in YOLO format?
- What is the exact label file structure?
- Does each image have one label file?
- Are empty label files used for images without events?
- What are the class names and class IDs?
- How many classes are expected?
- Are classes based on physical source, acoustic pattern, severity, operating condition, or another definition?
- Should the DETR project use exactly the same classes as the YOLO project?
- What rule should be used when the boundary of an abnormal region is ambiguous?
- Should the box include surrounding context or only the most visible abnormal pattern?

### 4.4 YOLO Compatibility

These questions are for data compatibility and fair comparison, not for implementing YOLO.

- Are existing labels stored as `class x_center y_center width height` normalized to image size?
- Are YOLO labels already checked visually?
- Is there a class mapping file such as `classes.txt` or `data.yaml`?
- Are the same labels intended to be used for both YOLO and DETR?
- If YOLO labels exist, can they be shared as the starting annotation source?

### 4.5 Dataset Split And Evaluation

- Is there an existing train, validation, and test split?
- If yes, should the DETR project use the same split?
- Are images from the same recording/session grouped to avoid data leakage?
- Which metric matters most: mAP, precision/recall, F1, missed detections, false alarms, or localization quality?
- Is the final comparison expected to be against the existing YOLO result?
- Are there operating conditions or scenarios that should be reported separately?

### 4.6 Labeling Work

- Do I need to help label spectrogram images?
- Which annotation tool should be used?
- What format should new annotations be exported in?
- Who reviews uncertain boxes?
- Is there a written labeling rule or example image set?
- How should disagreements or ambiguous regions be recorded?
- How many images should be labeled first for a pilot check?

## 5. Files To Request

Ask for a small example package first, not the full dataset immediately. The minimum useful package is:

- 5-10 spectrogram images.
- Matching label files for those images, if available.
- Class definition file, such as `classes.txt`, `data.yaml`, or equivalent.
- One screenshot or example showing correct boxes overlaid on spectrograms.
- Dataset folder structure.
- Existing train, validation, and test split files, if available.
- Any note describing spectrogram generation parameters.

If possible, request one example with no abnormal event and one example with multiple boxes.

## 6. Post-Meeting Immediate Step

After the meeting and example data transfer, the first technical step should be a data sanity check, not model training.

The immediate validation should:

- Load 5-10 spectrogram images.
- Parse existing labels.
- Draw boxes back onto the images.
- Confirm that class IDs and class names match.
- Convert labels to COCO-style JSON for DETR.
- Verify that converted boxes are visually identical to the original boxes.
- Identify any mismatch between image dimensions, normalized coordinates, class IDs, or empty labels.

Only after this check passes should the project proceed to a minimal DETR or Deformable DETR training run.

## 7. Initial Technical Direction

The preferred technical path is:

1. Treat spectrograms as image inputs.
2. Use existing annotation definitions where possible.
3. Convert YOLO-style labels to COCO-style annotations if YOLO labels are provided.
4. Start with a small DETR/Deformable DETR experiment after data verification.
5. Compare against the collaborator's YOLO setup only when data split and label definitions are aligned.

This keeps the project focused on the Transformer detector while preserving compatibility with the collaborator's existing work.

## 8. Scope Boundaries

This pre-data phase does not include:

- Implementing model training code.
- Recreating the collaborator's spectrogram generation pipeline.
- Reimplementing YOLO.
- Optimizing model accuracy.
- Designing final thesis figures or reports.

Those tasks should wait until example spectrograms and labels are available.

## 9. Open Assumptions To Confirm

- Spectrogram images already exist or will be provided by the collaborator.
- Labels probably need some review or additional annotation work.
- The expected target is a local time-frequency abnormal region.
- DETR/Deformable DETR is the intended model family.
- COCO-style annotation will be the internal training format for the Transformer pipeline.
