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
python capture_app/server.py      # then open the printed http://<pc-ip>:8000 on your phone
```

Pick the bin, the sticker's condition, the item and the split (test / val / train), then tap **Take photo**. Each photo goes to `data/real/images/<split>/`. The detector finds the sticker box and writes the label with the condition you picked, and the photo is logged in `data/real/photos.csv`. Test photos are never trained on: `train_detector.py` scores them as a held-out set at the end. Photos where no sticker is found get no label file. Label those by hand, or with `scripts/autolabel.py`.

## Next steps

- [x] Photos of the real BioTag stickers
- [ ] Add the sticker photos to `assets/stickers/`
- [ ] Real photos of covered, stained and damaged tags
- [ ] First training run
- [ ] Set up and test on the Jetson
