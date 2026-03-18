# Face Emotion Detection Starter

This project gives you a simple baseline for:

1. Training an emotion classifier on a face image dataset
2. Detecting faces in a new image or webcam frame
3. Predicting the emotion for each detected face

## Expected dataset layout

The training script supports either of these layouts:

### Option 1: Separate train and validation folders

```text
data/
  train/
    happy/
    sad/
    angry/
  validation/
    happy/
    sad/
    angry/
```

The script also accepts `val/` or `valid/` as the validation folder name.

### Option 2: One folder with class subfolders

```text
data/
  happy/
  sad/
  angry/
```

If you use option 2, the script automatically creates a validation split.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python3 train_emotion_model.py --data-dir data --epochs 10 --batch-size 32 --image-size 96 --num-workers 0
```

The best model is saved to `checkpoints/best_emotion_model.pt`.

## Predict on one image

```bash
python3 detect_faces.py \
  --checkpoint checkpoints/best_emotion_model.pt \
  --image sample.jpg \
  --output outputs/result.jpg
```

## Run on webcam

```bash
python3 detect_faces.py --checkpoint checkpoints/best_emotion_model.pt
```

Press `q` to close the webcam window.

## Notes

- This starter assumes your dataset images already mostly contain faces.
- Face detection at inference time uses OpenCV's built-in Haar cascade.
- For better accuracy later, we can upgrade this baseline to use a stronger detector like RetinaFace or YOLO-face and add better augmentation.
