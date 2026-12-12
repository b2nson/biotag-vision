# BioTag Vision

Computer vision for the BioTag smart bin (ECPE-196 Senior Project, University of the Pacific).

**Status: early work in progress.**

## Goal

A camera on an NVIDIA Jetson Orin Nano finds the BioTag sticker on an item and decides which bin it goes in (recycle, compost or landfill), even when the tag is covered, stained or damaged. The result shows on a screen, and an ESP32 opens the matching lid.

## Plan

1. Read the tag's code when it's visible.
2. If it can't be read, a YOLO model finds the tag and a small classifier reads it.
3. If the sticker can't be read, or there is no sticker, ask GreenPT (a vision AI) what the item is. Without GreenPT, the item classifier on the Jetson guesses from the whole frame.
4. If nothing is confident, send the item to landfill ("when in doubt, throw it out").

## What's here

| Folder | What it is |
|---|---|
| `scripts/` | Make training data, train and evaluate the models, export to the Jetson |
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

## Running on the Jetson with the Pi Camera v2.1

The Pi Camera v2.1 (IMX219) plugs into the Jetson's CSI connector and is read through GStreamer (`nvarguscamerasrc`), the same way as the JetsonHacks CSI-Camera examples. For cable and `jetson-io` setup, see `camera/README.md`.

One-time setup. The venv has to use JetPack's OpenCV, because pip's `opencv-python` has no GStreamer, so the camera won't open:

```bash
python3 -m venv --system-site-packages .venv      # system packages = JetPack OpenCV
.venv/bin/pip install -r requirements.txt
.venv/bin/pip uninstall -y opencv-python numpy scipy   # ultralytics pulls these in; use the system ones
.venv/bin/pip install "ml_dtypes>=0.5,<0.6"            # onnx needs it; 0.6+ needs NumPy 2
.venv/bin/python -c "import cv2, numpy; print(cv2.__version__, numpy.__version__)"   # expect 4.x, 1.26
.venv/bin/python -c "import onnx, scipy.optimize"       # the TensorRT engine build needs both
```

JetPack's OpenCV is built against NumPy 1.x. If NumPy 2 is in the venv, `import cv2` fails with "A module that was compiled using NumPy 1.x cannot be run in NumPy 2". Everything else in the venv has to work with NumPy 1.26 too: pip's SciPy 1.14+ and `ml_dtypes` 0.6+ don't, and without them `update_models_jetson.py` can't build engines.

Run the trained models on the camera:

```bash
.venv/bin/python app/run_bin.py --det models/biotag_det.pt --cls models/biotag_cls.pt --source usb --fullscreen
```

- `--source usb` uses the first USB webcam (the default bin service does this); `--source csi` for a Pi Camera, where `--flip 2` turns it if the camera is mounted upside down. The Jetson numbers CSI cameras in the order it finds them, not by connector: with only one connector turned on in `jetson-io` (e.g. `imx219-C`, the CAM1 port), that camera is `csi`. `csi:1` is only needed when both are on ("Camera IMX219 Dual").
- Default is 1280x720 at 60 fps, a native IMX219 mode. With the `.pt` models it runs at about 20-30 FPS.
- `--no-display --max-frames 150` is a quick check over SSH.
- After sorting an item, the bin waits for an empty view before counting the next one, so one item isn't counted twice. If you swap items without the view going empty, a different QR code counts as a new item straight away. A different bin counts after 10 steady frames (2× `--stable`). A second item for the same bin with an unreadable tag still needs the empty view.
- The screen layout comes from the Figma file [BioTag Bin Screen](https://www.figma.com/design/Oocve3b9zbsuCmi3gVSdun) and is drawn by `app/bin_screen.py`. The other bin app's screen (`jetson/biotag/display.py`) uses the same pieces, with system status in place of the session counts. Its colors are the Figma file's color variables. Text uses Inter, from `assets/fonts/` (SIL Open Font License). If Pillow or the fonts are missing, it falls back to OpenCV's built-in font.

### MobileNetV3 webcam demo

`models/mobilenetv3_webcam.py` runs the Keras waste classifier on the first USB webcam (`--camera 1` or `--camera /dev/video1` to pick one). It needs TensorFlow, which gets its own venv: the newest TensorFlow (2.22) needs NumPy 2, which breaks JetPack's OpenCV, and TensorFlow 2.17 needs an older `protobuf` and `ml_dtypes` than onnx in `.venv`, which breaks the engine build.

```bash
python3 -m venv --system-site-packages .venv-tf      # JetPack OpenCV and NumPy 1.26 again
.venv-tf/bin/pip install "tensorflow==2.17.*" "numpy<2"
.venv-tf/bin/python models/mobilenetv3_webcam.py      # q in the window quits
```

Installing TensorFlow into `.venv` gives TensorFlow 2.22, and the script crashes on start with "compiled against NumPy C-API version 0x12" and a segmentation fault.

To run it all the time, it's the user service `biotag-bin` ([jetson/biotag-bin.service](jetson/biotag-bin.service)), with the TensorRT engines and the lid servos. It starts with the desktop session, so the Jetson logs in to the desktop automatically (GDM autologin) and has screen lock, blanking and sleep turned off. Install steps are at the top of the service file.

**Lid servos:** with `--servo`, each bin has its own servo on the Jetson's 40-pin header: **recycle on pin 33, landfill on pin 15, compost on pin 31**. Sorting an item turns that bin's servo 90 -> 140 -> 90 degrees. Pins 33 and 15 have hardware PWM. Turn it on once with `sudo /opt/nvidia/jetson-io/jetson-io.py` (pin 33 = pwm5, 15 = pwm1), then reboot. Pin 31 has no hardware PWM, so compost uses software PWM, timed by a small separate process so the bin's main loop can't stretch the pulses. It's slightly less smooth, and its pulses stop while the lid rests. (Compost was on pin 32, but on our board pin 32's signal didn't reach the servo.) The hardware pins also need the 50 Hz clock overlay [jetson/dt/biotag-pwm-50hz.dts](jetson/dt/biotag-pwm-50hz.dts) (install steps at its top); without it they fail with "refused 50 Hz (EINVAL)". A servo that fails to start leaves that bin without a lid, and the bin keeps running. Change the pins with `--servo-pins recycle=33,landfill=15,compost=31`; a bin left out has no lid. Pins without hardware PWM also work, with software PWM, which is a little jittery.

```bash
systemctl --user status biotag-bin      # on the Jetson
journalctl --user -u biotag-bin -f
```

## Collecting real photos

```bash
python capture_app/server.py      # then open the printed https://<pc-ip>:8000 on your phone
```

The phone shows the live camera. Point it at a BioTag and tap **Detect**: the PC runs the same steps as the bin (detector, then the tag's code, then the classifier) and shows RECYCLE, COMPOST or LANDFILL. The first visit shows a certificate warning, because the server uses a self-signed certificate (phones only allow the live camera over https). Tap Advanced, then Proceed.

Without `--public` there is no sign-in: anyone who can reach the server can label and delete photos, so only run it like this on your own network. The server refuses requests that come through Tailscale Funnel or Cloudflare (from the internet) unless `--public` is on. `tailscale serve`, which only your tailnet can reach, still works.

- **Confident answer:** tap **Correct** to keep the photo as a labeled one (the detector's box and sticker condition become its label), or **Wrong**.
- **No sticker found, the classifier is unsure, or you tapped Wrong:** the photo is saved straight away to `data/real/images/test/`. Pick the right bin and sticker condition, and drag a box around the sticker if the detector didn't find one. The label file is written with your answers.
- **No box:** the photo moves to `data/real/needs_box/` so the test set only holds labeled photos.

- **Item with no BioTag at all:** pick the bin and **No tag**. The whole photo goes to `data/real/no_tag/<bin>/`. The item classifier (below) trains on these; the sticker models never use them. You can also drag a box around each item (optional, up to 20). Boxes are saved to `data/real/item_boxes/<photo>.txt` as `0 x y w h` lines, to train our own item detector later. To box older photos, open them from History.

The counters show detections since the server started, labeled photos per bin, and no-tag photos per bin. Every photo is logged in `data/real/photos.csv` with its bin, condition, item, what the model predicted, and `source` (`confirmed` for a Correct tap).

### Items with no BioTag (GreenPT)

When the detector finds no sticker, the server can ask a GreenPT vision model (`glm-5.3-flash`) to name the item and its bin. Put your GreenPT API key in `capture_app/.greenpt_key`, which git ignores, or in the `GREENPT_API_KEY` environment variable. Never put it in `index.html` or commit it. Without a key, everything else works as before.

### Sharing the app publicly

```bash
python capture_app/server.py --public --http      # Tailscale Funnel adds https
tailscale funnel 8000                             # prints a public https://….ts.net link
```

Funnel has to be turned on once in the Tailscale admin console. In public mode:

- **Visitors get the full app for their own photos:** scan, Correct/Wrong, label, box, delete and History. They only see and change photos sent from the same browser (a random id in a cookie; clearing cookies loses that history). Others' photos can't be opened, edited or deleted. The `owner` column of `photos.csv` is a hash of that id, and is empty for your own photos.
- **Visitors' labels count like yours.** They go into the test set and from there into training, and the Jetson uses test photos to decide whether to switch models. Check rows with an `owner` before training.
- **What is saved:** for an item with no BioTag, GreenPT names the item and bin, and the photo goes to `data/real/no_tag/<bin>/` with `source` set to `greenpt`. Anything else that can't be read goes to the test set, unlabeled. The visitor can label, fix or delete it.
- **Rate limits per visitor:** 10 scans a minute, 150 a day, 40 GreenPT lookups a day, 60 saved photos a day and 30 changes a minute. There's also a cap of 400 GreenPT lookups a day for everyone combined, to control cost. Limits reset when the server restarts.
- **Uploads:** JPEG only, up to 8 MB and 40 megapixels.
- **Storage cap:** visitors' photos stop being saved once `data/real` reaches `--max-storage-gb` (default 5). Scanning still works.
- **You are the admin:** the server prints an admin link (`/?admin=…`, key in `capture_app/.admin_key`). Open it once on each of your devices to see and edit everyone's photos, with no limits. Your devices stay signed in for 90 days. Devices signed in before December 2026 still have the key itself in their cookie. The server still accepts that cookie and swaps it for the new one on the next visit. To replace the key and sign every device out, restart with `--new-admin-key`.

GreenPT's bins can be wrong, so check the `source = greenpt` photos before training an item classifier on them.

### Running the app on the Jetson (no PC needed)

The public app runs on the Jetson as the systemd user service `biotag-capture` ([jetson/biotag-capture.service](jetson/biotag-capture.service)), behind `tailscale funnel --bg 8000`. It uses the Jetson's TensorRT engines and saves photos to `~/biotag-data/real` on the Jetson. It keeps running when the PC is off and starts again after a reboot.

Each night `train_overnight.py` first runs `scripts/pull_photos_jetson.py`, which sorts the Jetson's labeled photos into train/val/test and copies them into this PC's `data/real/`. Photos deleted in the app on the Jetson are not deleted on the PC. After the morning model update, the app restarts with the new engines.

```bash
systemctl --user status biotag-capture       # on the Jetson
journalctl --user -u biotag-capture -f       # its log
```

## Training on real photos

```bash
python scripts/prepare_real.py    # train_overnight.py runs this for you
```

This moves about 65% of the labeled test photos to `train/` and 15% to `val/`. The other 20% stay in `test/` and are never trained on. The choice comes from each file name, so running it again never moves a photo twice. It also crops every real sticker into the classifier's data (`data/cls/<split>/<bin>/real_*.jpg`, 10 copies each), so the bin classifier learns from real stickers, not only synthetic ones. After training, `train_detector.py` and `train_classifier.py` each print a separate score for the real test photos.

Photos marked **No tag** are also used by the detector, as examples of what is *not* a BioTag. `prepare_real.py` links them into `data/det_neg/` with empty label files (3 copies each in train). About 20% stay out of training, using the same file-name rule, so `evaluate.py` can still count false alarms on photos the detector never saw. Add `--neg-human-only` to leave out no-tag photos that only GreenPT labeled, in case one of them has a sticker the detector missed.

The synthetic data teaches the same lesson. 20% of images have no BioTag, and most of those get a look-alike instead: a generated plain label, barcode sticker, two-tone panel, can or green leaf. 35% of the images with a tag also get one. To add real look-alikes, put PNGs or photos of other labels and logos (anything that isn't a BioTag) in `assets/distractors/`, and `make_synthetic.py` will use them too.

## Evaluating the models

```bash
python scripts/evaluate.py              # train_overnight.py runs this after training
python scripts/evaluate.py --device 0   # on the GPU
```

This writes a report to `reports/eval_<date>_<time>/report.html`. Open it in a browser; it also prints well. It covers:

- **Training vs validation vs test:** the same scores on synthetic images, real training photos, real validation photos and held-out real photos, plus how big the gap is. A small drop is normal. A large one means the model doesn't carry over to real photos.
- **Detector:** a 2x2 confusion matrix (TP / FP / FN / TN), precision, recall, F1, mAP50 and mAP50-95, and a confusion matrix for the sticker's condition.
- **Sticker classifier:** a confusion matrix and per-bin precision / recall / F1 on the true sticker boxes, and how often the QR code can be read.
- **Full pipeline:** photo in, bin out, with the same steps and thresholds as `run_bin.py`. Accuracy is broken down by decision source (QR, AI, item classifier, unsure), by sticker condition and by item.
- **Item classifier:** its own confusion matrix on the no-tag photos.
- **Response time:** mean, median, 95th percentile and worst case for each step, in milliseconds.
- **Training curves:** loss and accuracy per epoch from `runs/*/results.csv`, the best epoch, and whether training had leveled off or started to overfit.

Every percentage shows its photo count and a 95% confidence interval. The script also writes `metrics.json` and `per_photo.csv` next to the report, and adds one line per run to `reports/history.csv` so you can compare models over time.

**On the Jetson.** The same script runs on the Orin Nano and gives the bin's own numbers:

```bash
cd ~/repos/BioTag/biotag-vision
.venv/bin/python scripts/evaluate.py
```

- It uses the TensorRT engines the bin runs (`models/*.engine`) when they exist. Add `--pt` to score the `.pt` files instead, for example to check that FP16 engines didn't lose accuracy.
- It reads the phone app's photos from `~/biotag-data/real` (or `$BIOTAG_REAL_DIR`).
- The report names the Jetson model, power mode (`nvpmodel`) and JetPack (L4T) version.
- If the bin is running, the report notes that it shares the GPU and slows the timings. For clean numbers, run `systemctl --user stop biotag-bin` first and start it again after.
- `update_models_jetson.py` writes a report after every nightly model update (step 5 below).
- **Viewing reports:** open the phone app with the admin link, then ☰ → **Model reports**. It lists every report with its held-out accuracy, macro F1 and time per photo; tap one to open it. Visitors don't see the menu item, and `/reports` returns "not found" for them. The `reports/` folder is ignored by git on every computer.

## Items with no BioTag (item classifier)

A third model, `models/biotag_item.pt`, looks at the whole camera frame and says which bin the item belongs in, or `empty` when nothing is there. `run_bin.py` uses it to tell when an item is there and, when GreenPT is off or can't answer, to pick the bin. The order is: QR code, then sticker classifier, then GreenPT, then item classifier, then landfill if unsure. It loads automatically when it sits next to `--cls` with the same file type (`biotag_item.pt` beside `biotag_cls.pt`, or `.engine` beside `.engine`). `--no-item` turns it off.

### GreenPT on the bin

When the sticker classifier is unsure, or there's no sticker but an item is there, `run_bin.py` sends one camera frame to GreenPT (the same `glm-5.3-flash` model as the capture app) and sorts by its answer. The key setup is the same as for the capture app: `capture_app/.greenpt_key` or `GREENPT_API_KEY`. Without a key, the bin works as before.

- GreenPT is asked **once per item**, in the background. While it answers (usually a second or two), the screen shows "Asking GreenPT about this item" and nothing is sorted.
- GreenPT's answer is final, however sure it is. Set `--greenpt-conf` (default 0) to use the item classifier when GreenPT is less sure than that.
- No answer within `--greenpt-timeout` seconds (8), or an error: the item classifier decides instead.
- `--greenpt-hour` (120) caps the requests per hour, to control cost. After that, the item classifier decides until the hour is up.
- A **GreenPT thinks** box under the details shows GreenPT's bin, how sure it is, the item and its reason, or "Looking at the item…" while it answers. The item also goes in the `payload` column of `logs/scan_events.csv`, with `source` set to `GREENPT`.
- `--no-greenpt` turns it off. Turn it off if camera frames must not leave the Jetson: they are sent to GreenPT's servers. It isn't used with `--trigger`.

### Is the AI right?

After every sort that wasn't read from a QR code (sticker AI, GreenPT, item classifier or unsure), the bin screen asks **Is the AI right?** with two buttons, **Right** and **Wrong**. Tap one on a touchscreen, click it with a mouse, or press **Y** or **N** on a keyboard.

- Each answer is added to `logs/feedback.csv` (next to `--log`): the time, the answer, the bin, who decided it, its confidence, and GreenPT's item and reason. The camera frame the bin sorted by is saved to `data/feedback/right/` or `data/feedback/wrong/`. Use the wrong ones to see what the models get wrong, and label them for retraining.
- The buttons stay up for `--feedback-secs` seconds (15), or until the next item is placed. The result card stays on screen while they're up.
- `--no-feedback` hides them. `--feedback-dir` changes where the photos go.

### Boxes around items

```bash
python app/run_bin.py ... --item-boxes yolo26s.pt
```

This runs a second detector that draws a box and a bin on each item. It only boxes the stock model's trash-like classes (bottle, cup, bowl, banana...), so it misses things like chip bags and wrappers; those still get the whole-frame answer. A lone item is judged by the whole frame, the same as without boxes. Several items are each judged by a wide crop, and a BioTag inside a box decides that item's bin. If the items in view go in different bins, nothing is sorted until they're shown one at a time.

It trains on:
- `data/no_tag_public/<bin>/`: public datasets sorted by `scripts/sort_public_datasets.py`. This folder is gitignored, so run that script on the training PC too.
- `data/real/no_tag/<bin>/`: phone app photos marked **No tag**. Each counts 5 times, because they come from your own cameras.
- `data/real/empty/`: the empty scan area, for the `empty` class. Capture it on the bin's own camera, mounted in place: `python scripts/capture_empty.py --source usb`. Vary what it sees while it runs (hands, people walking past, lights on and off).

```bash
python scripts/train_items.py --device 0     # train_overnight.py runs this after the sticker models
```

Classes are balanced (capped at 900 training photos each, small classes repeated), and the script prints a table of right and wrong answers per class. Without `empty` frames, `run_bin.py` only uses the item classifier with `--trigger`, because it can't tell when an item is there. The public photos show items on plain backgrounds, so expect lower accuracy on the live camera until you add your own No tag photos.

## Getting new models onto the Jetson

At the end of every overnight run, `train_overnight.py` calls `scripts/send_to_jetson.py`, which copies the new `.pt` files to the Jetson over Tailscale (`biotag@biotag`, repo `~/repos/BioTag/biotag-vision`). It then runs `scripts/update_models_jetson.py` there:

1. Builds FP16 TensorRT engines from the new models (10–20 min).
2. Scores the new engines and the current ones on the real test photos: share of stickers found, share read as the right bin, and speed.
3. Switches to the new engines (`models/biotag_det.engine`, `models/biotag_cls.engine`) only if they score at least as well. The old ones are kept in `models/previous/`. If an item classifier was sent, `models/biotag_item.engine` is built and swapped in without scoring, because there are no labeled no-tag test photos on the Jetson yet.
4. Restarts the bin (user service `biotag-bin`) and the phone app (`biotag-capture`), if they're running.
5. Writes the full evaluation report (`scripts/evaluate.py`) for the engines now in use, with this Jetson's response times. Open it from the phone app: ☰ → Model reports. `--no-report` skips this step, and `--eval-only --no-report` just scores the current engines.

Each result is a line in `logs/model_updates.log` on the Jetson. If the Jetson is off or the hand-off fails, the models stay on the PC, and you can run `python scripts/send_to_jetson.py` later.

One-time setup on the Jetson: JetPack 7.2 (`sudo apt install nvidia-jetpack`), this PC's SSH key in `~/.ssh/authorized_keys`, and a venv with GPU PyTorch:

```bash
python3 -m venv --system-site-packages .venv     # system site packages = JetPack's TensorRT
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install ultralytics
```

## Next steps

- [x] Photos of the real BioTag stickers
- [ ] Add the sticker photos to `assets/stickers/`
- [ ] Real photos of covered, stained and damaged tags
- [ ] First training run
- [ ] Set up and test on the Jetson
