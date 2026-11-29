# BioTag Vision

Computer vision for the BioTag smart bin (ECPE-196 Senior Project, University of the Pacific).

**Status: early work in progress.**

## Goal

A camera on an NVIDIA Jetson Orin Nano finds the BioTag sticker on an item and decides which bin it goes in (recycle, compost or landfill), even when the tag is covered, stained or damaged. The result shows on a screen, and an ESP32 opens the matching lid.

## Plan

1. Read the tag's code when it's visible.
2. If it can't be read, a YOLO model finds the tag and a small classifier reads it.
3. If the model isn't confident, send the item to landfill ("when in doubt, throw it out").

## What's here

| Folder | What it is |
|---|---|
| `scripts/` | Make training data, train the models, export to the Jetson |
| `app/` | Live camera + screen app |
| `capture_app/` | Phone web app for taking labeled photos of real trash into `data/real/` |
| `esp32/` | Starter code for the bin's lid controller |
| `assets/stickers/` | Photos of the BioTag stickers, one folder per bin |

## Quick start

```bash
pip install -r requirements.txt
python scripts/make_demo_stickers.py
python scripts/make_synthetic.py --n 4000
python scripts/train_detector.py
python scripts/train_classifier.py
```

## Collecting real photos

```bash
python capture_app/server.py      # then open the printed https://<pc-ip>:8000 on your phone
```

The phone shows the live camera. Point it at a BioTag and tap **Detect**: the PC runs the same steps as the bin (detector, then the tag's code, then the classifier) and shows RECYCLE, COMPOST or LANDFILL. The first visit shows a certificate warning, because the server uses a self-signed certificate (phones only allow the live camera over https). Tap Advanced, then Proceed.

- **Confident answer:** tap **Correct** to keep the photo as a labeled one (the detector's box and sticker condition become its label), or **Wrong**.
- **No sticker found, the classifier is unsure, or you tapped Wrong:** the photo is saved straight away to `data/real/images/test/`. Pick the right bin and sticker condition, and drag a box around the sticker if the detector didn't find one. The label file is written with your answers.
- **No box:** the photo moves to `data/real/needs_box/` so the test set only holds labeled photos. Tap it under Recent later to add the box.

- **Item with no BioTag at all:** pick the bin and **No tag**. The whole photo goes to `data/real/no_tag/<bin>/`, no box needed. That's the folder layout an item classifier (like the MobileNetV3 model) trains on; the sticker models never use these photos.

The counters show detections since the server started, labeled photos per bin, and no-tag photos per bin. Every photo is logged in `data/real/photos.csv` with its bin, condition, item, what the model predicted, and `source` (`confirmed` for a Correct tap).

## Training on real photos

```bash
python scripts/prepare_real.py    # train_overnight.py runs this for you
```

This moves about 65% of the labeled test photos to `train/` and 15% to `val/`. The other 20% stay in `test/` and are never trained on. The choice comes from each file name, so running it again never moves a photo twice. It also crops every real sticker into the classifier's data (`data/cls/<split>/<bin>/real_*.jpg`, 10 copies each), so the bin classifier learns from real stickers, not only synthetic ones. After training, `train_detector.py` and `train_classifier.py` each print a separate score for the real test photos.

## Next steps

- [x] Photos of the real BioTag stickers
- [ ] Add the sticker photos to `assets/stickers/`
- [ ] Real photos of covered, stained and damaged tags
- [ ] First training run
- [ ] Set up and test on the Jetson
