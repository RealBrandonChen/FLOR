# FLOR: optical reservoir computing for fluorescence microscopy

This folder contains the code for the paper *Optical reservoir computing for fluorescence microscopy*. FLOR displays each fluorescence frame as a binary pattern on a digital micromirror device (DMD), next to the current reservoir state. A multimode fiber (MMF) mixes the light from both, and a camera records the speckle at the fiber output. The speckle, combined with the previous state, becomes the next reservoir state. Only a linear readout is trained.

The reservoir runs either on the optical setup (ViALUX DMD, MMF and Basler camera) or in simulation, which needs no hardware. This README covers installation, data, the optical setup and its settings (DMD, camera, synchronization), alignment checks, and how to run each notebook.

## Contents

| File | Task | Paper |
|---|---|---|
| [reservoir_estimator_v3.py](reservoir_estimator_v3.py) | `Reservoir`: classification, clustering and forecasting of image sequences, simulated or on the optical setup. `OpticalSetup`: control of the DMD and the camera | Methods |
| [F3_2_2_HeLa_singleCell_experiment.ipynb](F3_2_2_HeLa_singleCell_experiment.ipynb) | Classifies single HeLa cells by their labeling, nucleus (SYTO 16) or membrane (WGA594), then the cells of a new field of view | Fig. 3i–l, Supplementary Fig. 10 |
| [F4_1_4_HeLa_Cell_Death_Events_v3_3classes.ipynb](F4_1_4_HeLa_Cell_Death_Events_v3_3classes.ipynb) | Classifies 12-frame sequences of single HeLa cells as control, apoptosis (staurosporine) or necrosis (H₂O₂): grid search, confusion matrix, ROC curves, misclassified cells | Fig. 4i–k, Supplementary Fig. 11 |
| [F4_3_1_Cardiomyocytes_contraction_2D_predict=fast_v1.ipynb](F4_3_1_Cardiomyocytes_contraction_2D_predict=fast_v1.ipynb) | Forecasts 200 frames (2 s) of Ca²⁺ transients in an isoproterenol (ISO)-treated cardiac organoid: forecast frames, kymographs, SSIM and RMSE, cardiac parameters | Fig. 5b–f, Supplementary Fig. 13, Supplementary Video 3 |

## 1. Installation

The code was tested with Python 3.11.6.

```
conda create -n flor python=3.11.6
conda activate flor
pip install numpy==2.2.6 scipy==1.16.3 scikit-learn==1.7.2 scikit-image==0.25.2 opencv-python==4.12.0.88
pip install matplotlib==3.10.7 pandas==2.3.3 tifffile==2025.10.16 tqdm==4.67.1 jupyterlab ipywidgets
```

For the optical setup (Windows only), also install:

```
pip install ALP4lib==1.0.3 pypylon==3.0.0
```

and the vendor software:

- **ViALUX ALP-4.3 API**, supplied with the DMD. ALP4lib finds `alp4395.dll` through the registry entry written by the installer. If it reports `Cannot auto detect libDir!`, pass `alp_lib_dir='C:/Program Files/ALP-4.3/ALP-4.3 high-speed API/'` to `Reservoir`: the folder that contains `x64/alp4395.dll`.
- **Basler pylon Camera Software Suite**, which installs the camera driver and pylon Viewer (useful for alignment).

The hardware packages are imported only when `testing_mode='optical'`, so simulations run on any operating system.

Start Jupyter in this folder, so that the notebooks import `reservoir_estimator_v3.py` and find `datasets/`:

```
cd FLOR_github
jupyter lab
```

The notebooks save their figures in `Figures/` under the working directory.

## 2. Data

Download the datasets (see Data availability (https://doi.org/10.5281/zenodo.25668150) in the paper) into `datasets/` in this folder, then set the paths at the top of each notebook.

| Notebook | Path variable | Data |
|---|---|---|
| F3_2_2 | `base_path = "datasets/HeLa_WF"` | `cropped_Syto16/` and `cropped_WGA594/`: 952 single-cell crops each, 80 × 80 px TIFF, labels 0 (nucleus) and 1 (membrane). Split 80/20, stratified, `random_state=42`: 1,523 training and 381 test crops |
| | `base_path = "datasets/HeLa_WF/FOV_classification/group3"` | New sample: `cropped_Syto16/` (58 crops) and `cropped_WGA594/` (41 crops) |
| | `data_dir = Path('datasets/HeLa_WF/FOV_classification/group3')` (segmentation cell) | The same folder, with `HeLa_15_Syto16.tif`, `HeLa_26_Syto16.tif` and `Composite.tif`. `FOV_classification.png` is saved there |
| F4_1_4 | `base_dir` | `X_train.npy` (1,822 × 12 × 80 × 80) and `X_test.npy` (456 × 12 × 80 × 80): 16-bit sequences of 12 frames. `y_train.npy` and `y_test.npy`: labels 0 (control), 1 (apoptosis), 2 (necrosis) |
| F4_3_1 fast | `tif_path` | 8-bit TIFF stack of the ISO-treated organoid: 1,500 frames recorded at 100 Hz, resampled to 100 × 100 px. Frames 0–644 train the readout; frames 645–1,259 are the test movie |

## 3. Optical setup

### 3.1 Components

Supplementary Fig. 1 shows a photograph of the setup.

| Item | Supplier and part number |
|---|---|
| CW laser, 488 nm | Coherent OBIS LS 488 |
| DMD | ViALUX V-7001 |
| Multimode fiber | Thorlabs FG050UGA: step index, 50 µm core, NA 0.22; 10 mm long |
| CMOS camera | Basler ace acA640-750um |
| Objective lenses 1, 2 | Olympus 1-U2B225 (alternative for objective 2: Nikon MUE42100) |
| Lens 1 | Thorlabs A110TM-A, f = 6.24 mm (alternative: Olympus 1-U2B225) |
| Lens 2 | Thorlabs AC254-150-A-ML, f = 150 mm |
| Lenses 3, 5 | Thorlabs AC254-200-A-ML, f = 200 mm |
| Lens 4 | Thorlabs AC254-75-A-ML, f = 75 mm |
| Mirrors 1, 2, 5 | Thorlabs PF10-03-G01 |
| Mirrors 3, 4 | Thorlabs PF20-03-G01 |
| Iris | Thorlabs SM1D12D |
| ND filter sets | Thorlabs FW1AND |

The fiber holder is mounted on a three-axis translation stage with nanometer precision. A power meter is needed to optimize the coupling.

### 3.2 Light path

1. A 4-f system expands the 488 nm beam, which illuminates the DMD at 12°.
2. An iris in the Fourier plane selects the zero-order diffraction of the modulated beam. This plane is conjugate to the focal plane of the first objective and to the proximal end of the fiber.
3. The MMF is fixed in a metal fiber holder. The coupling between the objective and the fiber is optimized with the three-axis stage while reading the transmitted power on the power meter.
4. A second objective and a tube lens image the speckle at the distal end of the fiber onto the camera.
5. The DMD and the camera are synchronized in hardware (section 3.5).

### 3.3 DMD

| Setting | Notebook value | Notes |
|---|---|---|
| Device | ViALUX V-7001: 0.7″ XGA, 1,024 × 768 mirrors | ALP DMD type 4. Patterns take the size that the device reports |
| API | `alp_version='4.3'` | `alp_lib_dir=None` reads the library path from the registry |
| Bit depth | 1 bit | Set by the encoding: 8 bit for `'PWM'`, 1 bit otherwise (`dmd_bitdepth` is ignored) |
| Picture time | `framerate=1000`: 1,000 µs | Picture time = 10⁶ / `framerate` µs. Maximum rates of the V-7001: 22,727 Hz binary, 290 Hz with 8-bit PWM |
| Sequence | One picture, uploaded again at every step | Binary data in `ALP_DATA_BINARY_TOPDOWN` format: 8 mirrors per byte, leftmost mirror in the most significant bit, top row first (98,304 bytes per pattern) |
| Layout | `dmd_layout='left-right'` | Input frame on the left 768 × 512 mirrors, reservoir state on the right 768 × 512. `'top-bottom'` puts the input on the top 384 × 1,024 mirrors and the state below |
| Polarity | `dmd_invert=True` | The pattern is inverted before upload, for a fiber that collects the light of the OFF mirrors. Use `False` if it collects the ON light (section 3.6, step 6) |

`framerate` sets only how long each pattern is displayed. A reservoir step also includes encoding, upload and readout (section 3.5).

Each image is resampled to fill its half of the DMD in units of the encoding cell, then encoded. Resampling averages pixels to shrink and repeats them to enlarge, and does not keep the aspect ratio.

| `encoding_method` | Mirrors per pixel | Pixels per half (left-right) | Gray levels | Input frame | Reservoir state |
|---|---|---|---|---|---|
| `'byte2bit'` | 1 × 8 in a row, most significant bit on the left | 768 × 64 | 256 | The 8 bits of round(255 v) | Min-max scaled, then encoded as the input |
| `'macro_pixel'` | N × N (`macro_pixel_size=4`) | 192 × 128 | N² + 1 | round(v N²) mirrors ON, in dispersed (Bayer) order, or a fixed random order with `macro_pixel_fill='random'` | Min-max scaled, then encoded as the input |
| `'binary_threshold'` | 1 × 1 | 768 × 512 | 2 | ON where v > `threshold` (0.5) | ON where above its median |
| `'PWM'` | 1 × 1 | 768 × 512 | 256 | 8-bit gray level, displayed by pulse-width modulation | Min-max scaled to 0–255 |
| `None` | – | – | Analog | Simulation only | |

Input values v must lie in [0, 1]. `b.dmd_pattern(frame)` previews a pattern without the hardware (section 3.6, step 7).

### 3.4 Camera

| Setting | Notebook value | Notes |
|---|---|---|
| Camera | Basler ace acA640-750um: USB 3.0, monochrome, 640 × 480 px | The first camera that pylon finds. Its factory user set `Default` is loaded at start |
| Region of interest | `width_cam=64`, `height_cam=64` | Centered on the sensor. `cam_offset=(OffsetX, OffsetY)` sets another position |
| Pixel format | `cam_bitdepth='Mono8'` | Also `'Mono10'`, `'Mono12'` |
| Exposure | `cam_exposure=400` µs | Keep it shorter than the picture time; the module warns otherwise |
| Gain | `cam_gain=0` dB | |
| Trigger | `cam_trigger='hardware'` | Frame start on Line 1, rising edge (section 3.5) |
| Normalization | `cam_normalize='max'` | Each frame is divided by its maximum. `'full_scale'` divides by 2^bits − 1; `None` keeps raw counts |

The camera pixels are the reservoir nodes. With `n_res = width_cam * height_cam`, each pixel of the region of interest is one node. Otherwise each frame is resampled to `grid_shape(n_res)` pixels (1,600 → 40 × 40), with a warning. The notebooks use `n_res=1600` with a 64 × 64 region, so each speckle frame is averaged down to 40 × 40.

Keep the brightest speckle grains below saturation (255 in Mono8) with the ND filters or a shorter exposure.

### 3.5 Synchronization

**Wiring.** Connect the sync output of the DMD controller to the opto-isolated input Line 1 of the camera, together with its ground. The ViALUX and Basler manuals give the connector pinouts and signal levels.

**Settings applied by the module.**

- DMD: each displayed picture emits a sync pulse. ALP4lib's defaults apply: no delay, and the pulse lasts as long as the illumination.
- Camera: `TriggerSelector = FrameStart`, `TriggerSource = Line1`, `TriggerActivation = RisingEdge`, `TriggerMode = On`. Frames are grabbed one by one (`GrabStrategy_OneByOne`).

**One reservoir step** (`OpticalSetup.capture`):

1. Discard any frame waiting in the camera's output queue, for example from a spurious trigger.
2. Upload the pattern to the DMD (`AlpSeqPut`): the encoded input frame and reservoir state, side by side.
3. Display it once (`AlpProjStart`). Its sync pulse starts one exposure of `cam_exposure` µs.
4. Fetch that frame (`RetrieveResult`), with a timeout of 1 s + 5 × (picture time + exposure).
5. Wait for the end of the display (`AlpProjWait`).
6. Compute the new state from the frame. It is displayed at the next step.

So every frame belongs to the pattern of its own step.

**Timing.** At `framerate=1000` and `cam_exposure=400`, the exposure fits within the 1 ms display. The paper reports these times per frame (Supplementary Table 3):

| Encoding | Encoding time | Exposure | DMD upload | DMD display | 10 frames |
|---|---|---|---|---|---|
| Binary thresholding | < 0.1 ms | 0.4 ms | 1–2 ms | 1–2 ms | 27.9 ms |
| Byte-to-bit | 0.99 ms | 0.4 ms | 1–2 ms | 1–2 ms | 30.9 ms |
| Macro-pixel | 0.99 ms | 0.4 ms | 1–2 ms | 1–2 ms | 36.8 ms |

Byte-to-bit thus takes 3.09 ms per frame, about 324 frames per second. The rate on your setup depends on the PC and the USB connection. With `verbose=1`, `fit` and `predict_and_score` print the duration of the reservoir iterations.

**Software trigger.** `cam_trigger='software'` works without the sync cable. The DMD displays the pattern continuously, the camera is triggered by software 2 ms later, and the DMD is then halted. It is slower than the hardware trigger; use it to test the setup.

**Start-up output.** With `verbose=1`, opening the hardware prints:

```
Loading library: C:\Program Files\ALP-4.3/ALP-4.3 high-speed API/x64/alp4395.dll
DMD found, resolution = 1024 x 768.
Operating DMD type: 4
The resulting frame rate is: ...
Optical setup ready: DMD 1024 x 768 mirrors, picture time 1000 us; camera acA640-750um, 64 x 64 px at offset (x, y), exposure 400 us, hardware trigger.
```

### 3.6 Alignment and checks

1. **Display a test pattern.** This snippet alternates all mirrors OFF and all ON at 1 Hz, so the light that reaches the fiber blinks:

   ```python
   import numpy as np
   import ALP4

   dmd = ALP4.ALP4(version='4.3')                  # libDir=... if the registry lookup fails
   dmd.Initialize()
   n = dmd.nSizeX * dmd.nSizeY
   dmd.SeqAlloc(nbImg=2, bitDepth=1)
   dmd.SeqPut(imgData=np.concatenate([np.zeros(n), np.full(n, 255)]))   # one byte per mirror: 0 = OFF, 255 = ON
   dmd.SetTiming(pictureTime=500000)               # 0.5 s per picture
   dmd.Run()                                       # loops until Halt()
   # ... align steps 2 to 5 ...
   dmd.Halt(); dmd.FreeSeq(); dmd.Free()           # release the DMD before running the notebooks
   ```

2. **Illumination.** Expand the laser beam to fill the DMD, with an angle of incidence of 12°. Close the iris in the Fourier plane around the zero-order diffraction.
3. **Fiber coupling.** Place the proximal end of the fiber at the focus of the first objective. Maximize the transmitted power with the three-axis stage while reading the power meter at the distal end.
4. **Detection.** Focus the second objective and the tube lens on the distal end of the fiber, and check the speckle in pylon Viewer.
5. **Region of interest.** Center the speckle on the sensor, or read its offset in pylon Viewer and pass `cam_offset=(OffsetX, OffsetY)`.
6. **Trigger and polarity.** Capture the fiber output with all mirrors ON, then all OFF:

   ```python
   import numpy as np
   from reservoir_estimator_v3 import OpticalSetup

   with OpticalSetup(framerate=1000, width_cam=64, height_cam=64, cam_exposure=400) as optics:
       H, W = optics.dmd_shape
       all_on = optics.capture(np.packbits(np.ones((H, W), bool), axis=1).ravel())
       all_off = optics.capture(np.packbits(np.zeros((H, W), bool), axis=1).ravel())
   print('mean, all ON:', all_on.mean(), ' all OFF:', all_off.mean())
   ```

   `capture` returns a frame only if the sync pulse triggered the camera; otherwise it raises a timeout error (section 6). If the fiber output is brighter with all mirrors OFF, keep `dmd_invert=True`. If it is brighter with all mirrors ON, set `dmd_invert=False`.
7. **Intensity.** Capture the speckle of a typical encoded pattern, and keep its maximum below saturation:

   ```python
   from reservoir_estimator_v3 import Reservoir, OpticalSetup

   b = Reservoir(mode='supervised', testing_mode='optical', encoding_method='byte2bit',
                 n_res=64 * 64, width_cam=64, height_cam=64)
   pattern = b.dmd_pattern(frame)                   # frame: one input frame in [0, 1]. (768, 1024) bool, True = light into the fiber
   upload = b.dmd_pattern(frame, as_uploaded=True)  # the bytes sent to the DMD (inverted if dmd_invert)
   with OpticalSetup(framerate=1000, width_cam=64, height_cam=64, cam_exposure=400) as optics:
       speckle = optics.capture(upload)
   print('max count:', speckle.max())               # below 255 in Mono8
   ```

8. **Stability.** Record the speckle of a fixed random pattern every 10 s for 60 min, and compute its correlation with the first frame. The paper measured a correlation above 81% over 60 min (Supplementary Fig. 7).

   ```python
   import time
   import numpy as np
   from reservoir_estimator_v3 import OpticalSetup

   rng = np.random.default_rng(0)
   with OpticalSetup(framerate=1000, width_cam=64, height_cam=64, cam_exposure=400) as optics:
       H, W = optics.dmd_shape
       upload = np.packbits(rng.random((H, W)) > 0.5, axis=1).ravel()
       frames = []
       for _ in range(361):
           frames.append(optics.capture(upload).astype(float).ravel())
           time.sleep(10)
   correlation = [np.corrcoef(frames[0], f)[0, 1] for f in frames]
   ```

9. **Test run.** Run a notebook on a few sequences first (e.g. `X_train[:20]`) to check the loop and its speed.

## 4. Running the notebooks

All three notebooks are set to run on the optical setup (`testing_mode='optical'`). Without the hardware, set `testing_mode='naive_TM'` (random-matrix reservoir, the fastest) or `'digital_twin'` (a model of the fiber; add `fiber_core_um=50` for the fiber of the paper). The DMD and camera settings are then ignored, but the input frames and states are still encoded.

| Notebook | Settings | Reservoir steps (DMD patterns) | Time at 3.09 ms per step | Paper result |
|---|---|---|---|---|
| F3_2_2 | `byte2bit`, `n_res=1600`, 64 × 64 px, `framerate=1000`, 400 µs. Grid of 5 leak rates × 4 regularization strengths × 4 readouts; final model `leak_rate=0.1`, `train_method='LR'` | 1,904 per training and test run (each sequence is one image); 152,320 for the grid | 6 s; 8 min for the grid | 90.2% test accuracy |
| F4_1_4 | `byte2bit`, `n_res=1600`, 64 × 64 px, `framerate=1000`, 400 µs; the same 80-point grid | 27,336 per grid point (2,278 sequences × 12 frames); 2.19 million for the grid | 85 s per point; 1.9 h for the grid | 90.4% accuracy (412 of 456); AUC 0.926, 0.949, 0.995 |
| F4_3_1 fast | `mode='forecast'`, `macro_pixel`, `n_res=1600`, `leak_rate=0.1`, ridge readout (`train_alpha=0.25`). DMD and camera at the module defaults: 64 × 64 px, `framerate=1000`, 500 µs | 3,050: 645 for training, 415 through the test movie, and 199 × 10 for 10 forecasts of 200 frames | 9 s | SSIM above 0.9 |

- In a grid search, every grid point runs the reservoir again on the hardware, although the states depend only on the leak rate (and on `n_res` and the encoding), not on the readout. Reduce the grid if time is short, and check the stability (section 3.6, step 8) before long runs.
- The hardware opens at the start of `fit` and `predict_and_score` and closes at the end, also after an error or an interrupted cell. To keep it open across calls, use `with Reservoir(...) as b:` (section 5).
- `random_state` (default 42) seeds the initial states, the random matrices of `naive_TM`, the transmission matrix of `digital_twin` and the random macro-pixel order. The forecast notebook uses `random_state=None`, so its forecasts change from run to run. On the hardware, results also depend on the alignment and on speckle drift.

## 5. The `Reservoir` estimator

```python
from reservoir_estimator_v3 import Reservoir

# Classification: X has shape (n_sequences, T, rows, cols) or (n_sequences, T, rows * cols), values in [0, 1]
b = Reservoir(mode='supervised', testing_mode='optical', encoding_method='byte2bit',
              n_res=64 * 64, width_cam=64, height_cam=64, framerate=1000, cam_exposure=400,
              leak_rate=0.1, train_method='LR', train_alpha=1.0, verbose=1)
b.fit(X_train, y_train)
y_pred, accuracy = b.predict_and_score(X_test, y_test)

# Forecasting: one movie with shape (1, T, rows * cols)
f = Reservoir(mode='forecast', testing_mode='optical', encoding_method='macro_pixel',
              n_res=64 * 64, scale_input_MinMax=(0, 1), forget=0, leak_rate=0.1,
              rec_pred_steps=200, parallel_test_runs=10, train_method='ridge', train_alpha=0.25)
f.fit(movie_train)
forecast, score = f.predict_and_score(movie_test)   # forecast: (10, 200 * rows * cols)

# Keep the DMD and the camera open across calls
with Reservoir(mode='supervised', testing_mode='optical', encoding_method='byte2bit',
               n_res=64 * 64, width_cam=64, height_cam=64) as b:
    b.fit(X_train, y_train)
    y_pred, accuracy = b.predict_and_score(X_test, y_test)
```

Main parameters (sections 3.3 and 3.4 list the DMD and camera parameters):

| Parameter | Default | Meaning |
|---|---|---|
| `mode` | `'supervised'` | `'supervised'` (classification), `'unsupervised'` (clustering) or `'forecast'` |
| `testing_mode` | `'naive_TM'` | `'naive_TM'`: random matrices. `'digital_twin'`: model of the fiber. `'optical'`: the setup |
| `encoding_method` | `'byte2bit'` | `'byte2bit'`, `'macro_pixel'`, `'binary_threshold'`, `'PWM'`, or `None` (simulation only) |
| `n_res` | 4096 | Number of reservoir nodes (camera pixels in optical mode) |
| `leak_rate` | 0.1 | Weight a of the previous state |
| `n_roi` | 1 | Number of final states passed to the readout (classification, clustering) |
| `train_method`, `train_alpha` | `'Ridge'`, 10 | Readout and its regularization. Classification: `'Ridge'`, `'SGD'`, `'LR'` (C = `train_alpha`), `'Perceptron'`. Forecasting: `'ridge'`, `'explicit'`, `'explicit_sklearn'`, `'sgd'`, `'ridge_parallel'`. Clustering: `'KMeans'`, `'GMM'` |
| `rec_pred_steps`, `parallel_test_runs`, `forget` | 1, 1, 100 | Forecasting: frames per forecast, number of forecasts, initial training states left out |
| `input_scale`, `res_scale`, `bias_scale` | 1.0, None, None | Weight scales of `naive_TM` |
| `input_size` | None | Resamples frames before encoding in simulation, to save memory |
| `fiber_core_um`, `fiber_NA`, `wavelength_nm` | 105, 0.22, 488 | Fiber of `digital_twin`, which guides round(V²/2) modes. For the fiber of the paper use `fiber_core_um=50` (2,507 modes, both polarizations) |
| `random_state` | 42 | Seed of all random numbers |

**State update.** With input frames u_t, encoding e(·) and leak rate a:

- `optical` and `digital_twin`: x_t = (1 − a) I_t + a x_{t−1}, where I_t is the normalized camera frame (or simulated speckle).
- `naive_TM`: x_t = (1 − a) f(W_in e(u_t) + W_res e(x_{t−1})) + a x_{t−1} + b, where f is the identity by default and the bias b is used in forecast mode.

The paper writes R(t+1) = (1 − γ) R(t) + γ f(·), so **γ = 1 − a**: the leak rates 0.1–0.9 of the notebooks are γ = 0.9–0.1 in the paper.

## 6. Troubleshooting

| Message or symptom | What to check |
|---|---|
| `No camera frame within ... ms: check that the DMD sync output is wired to camera input Line1` | The camera received no trigger. Check the cable, its ground, and the Line 1 status in pylon Viewer. `cam_trigger='software'` tells a trigger problem from a camera problem |
| `Cannot auto detect libDir!` | Pass `alp_lib_dir`, the folder that contains `x64/alp4395.dll` |
| `testing_mode='optical' needs ALP4lib ...` or `... needs pypylon` | Install the hardware packages (section 1) |
| Error when the DMD opens | Another program or kernel still holds the DMD, for example the test pattern of section 3.6 without `dmd.Free()`. Close it or restart that kernel |
| Warning: `n_res = ... differs from the camera ROI` | Intended if the state grid is resampled. Otherwise set `n_res = width_cam * height_cam` |
| Warning: `cam_exposure ... is longer than the DMD picture time` | Shorten `cam_exposure` or lower `framerate` |
| Warning: `The camera delivered a frame without a DMD picture` | Spurious triggers, e.g. electrical noise on the trigger line. Such frames are discarded, but check the cable |
| Warning: `The input frames exceed [0, 1]` | Scale the data to [0, 1], e.g. with `scale_input_MinMax=(0, 1)` when forecasting |
| Saturated or flat speckle | Add ND filters or shorten the exposure |

## Citation

If you use this code, please cite *Optical reservoir computing for fluorescence microscopy*. <!-- TODO: authors, journal, year, DOI -->

The latest version of the code is at https://github.com/ShuJiaLab/FLOR.
