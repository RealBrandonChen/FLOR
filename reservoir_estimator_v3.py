"""
FLOR: reservoir computing with a multimode-fibre optical reservoir.

`Reservoir` is one scikit-learn style estimator for the tasks of the FLOR notebooks:

    mode='supervised'    classify sequences of frames          fit(X, y)     predict_and_score(X, y)
    mode='unsupervised'  cluster sequences of frames           fit(X)        predict_and_score(X, y_true)
    mode='forecast'      forecast the next frames of a movie   fit(movie)    predict_and_score(movie)

and three ways to run the reservoir (`testing_mode`):

    'naive_TM'      simulation with random real projections W_in and W_res (fast; alias 'simulation')
    'digital_twin'  simulation of the fibre: a random complex transmission matrix with as many modes as the
                    fibre guides, the light of the input and of the state added coherently, and the output
                    intensity recorded by a camera of the same bit depth
    'optical'       the hardware: the Vialux DMD shows the encoded input frame and the encoded reservoir state
                    side by side, the multimode fibre mixes them, and the Basler camera records the output
                    speckle, which becomes the new reservoir state

At every step the input frame u_t and the reservoir state x_{t-1} are encoded as DMD mirror patterns
(`encoding_method`), in all three testing modes:

    'binary_threshold'  one mirror per pixel; input ON where u > threshold, state ON where x > its median
    'macro_pixel'       N x N mirrors per pixel, round(v N^2) of them ON, in dispersed (Bayer) or fixed random order
    'byte2bit'          the 8 bits of round(255 v) on 8 adjacent mirrors of a row, most significant bit first
                        (the byte layout of ALP_DATA_BINARY_TOPDOWN)
    'PWM'               8-bit grey levels, shown by the DMD's pulse-width modulation (8-bit values in simulation)
    None                no encoding, analog values (simulation only)

Values v are in [0, 1]: input frames are clipped to [0, 1], states are min-max scaled per frame. The state is
updated with the leak rate a, which weights the previous state (the paper's gamma = 1 - a):

    optical, digital_twin:  x_t = (1 - a) I_t + a x_{t-1},   I_t = camera frame of the fibre output
    naive_TM:               x_t = (1 - a) f(W_in e(u_t) + W_res e(x_{t-1})) + a x_{t-1} + b

with e() the encoding, f the activation (identity by default) and b a random bias (forecast mode only).
With encoding_method=None and testing_mode='naive_TM', mode='forecast' computes the same forecast as
reservoir_estimator_2D_pred_v2.py for the same random_state.

The data utilities for forecasting (roll_and_concat, scale, data_preprocessing) are also available as
data_utils.<name>, as in Archive/data_utils.py.
"""

import os
import re
import time
import warnings
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import sklearn.linear_model
from sklearn import preprocessing
from sklearn.base import BaseEstimator
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, auc, confusion_matrix, ConfusionMatrixDisplay, roc_curve,
                             silhouette_samples, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import LabelBinarizer, normalize
from sklearn.utils.validation import check_is_fitted, check_random_state
from scipy.linalg import lstsq
from scipy.ndimage import zoom
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage

try:                                    # resampling of frames to the DMD (scipy is used without OpenCV)
    import cv2
except ImportError:                     # pragma: no cover
    cv2 = None
try:
    from tqdm.auto import tqdm
except ImportError:                     # pragma: no cover
    def tqdm(iterable=None, **kwargs):
        return iterable


# =====================================================================================================
# Data utilities for forecasting (as in Archive/data_utils.py); the notebooks call them data_utils.<name>
# =====================================================================================================
def roll_and_concat(input_data, roll_num=1):
    """
    (n_sequence, T, D) -> (n_sequence, T, D * roll_num): at every time step, the next roll_num frames
    concatenated (the sequence is rolled, so the last time steps wrap around to its start).
    """
    n_sequence, sequence_len, input_dim = input_data.shape
    rolled_data = np.zeros((n_sequence, sequence_len, input_dim * roll_num))
    for i_roll in range(roll_num):
        rolled_data[:, :, i_roll * input_dim:(i_roll + 1) * input_dim] = np.roll(input_data, -i_roll - 1, axis=1)
    return rolled_data


def scale(array, min_max, in_place=False):
    """Scales every sequence of an (n_sequence, T, D) array to min_max = (low, high), one min and max per sequence."""
    if in_place:
        a = array.min(axis=(-1, -2))
        b = array.max(axis=(-1, -2))
        array = np.transpose(array, axes=(1, 2, 0))
        array -= a
        array /= b - a
        array *= min_max[1] - min_max[0]
        array += min_max[0]
        return np.transpose(array, axes=(2, 0, 1))
    a = array.min(axis=(-1, -2))
    b = array.max(axis=(-1, -2))
    return (min_max[0] + (min_max[1] - min_max[0]) * (array.T - a) / (b - a)).T


def data_preprocessing(data, standardize=None, scale_min_max=None):
    """
    Standardises (zero mean and unit variance per feature, in place) and/or min-max scales an
    (n_sequence, T, D) dataset; scale_min_max is None/False or (low, high).
    """
    if standardize:
        for i in range(data.shape[0]):
            preprocessing.scale(data[i, :, :], axis=0, copy=False)
    if scale_min_max:
        data = scale(data, scale_min_max)
    return data


data_utils = SimpleNamespace(roll_and_concat=roll_and_concat, scale=scale, data_preprocessing=data_preprocessing)


# =====================================================================================================
# DMD encodings: the encoders of Supplementary S1 / S2 and utils/DMD_image_encoding.ipynb
# =====================================================================================================
_ENCODINGS = {
    'none': None, 'analog': None, 'identity': None,
    'binary_threshold': 'binary_threshold', 'threshold_binary': 'binary_threshold',
    'threshold': 'binary_threshold', 'naive_threshold': 'binary_threshold',
    'macro_pixel': 'macro_pixel', 'macropixel': 'macro_pixel', 'macro_intensity': 'macro_pixel',
    'byte2bit': 'byte2bit', 'byte_to_bit': 'byte2bit', 'byte_2_bit': 'byte2bit',
    'pwm': 'PWM',
}
_TESTING_MODES = {
    'naive_tm': 'naive_TM', 'naive': 'naive_TM', 'simulation': 'naive_TM',
    'digital_twin': 'digital_twin', 'twin': 'digital_twin',
    'optical': 'optical', 'experiment': 'optical', 'hardware': 'optical',
}
_MODES = {
    'supervised': 'supervised', 'classification': 'supervised',
    'unsupervised': 'unsupervised', 'clustering': 'unsupervised',
    'forecast': 'forecast', 'forecasting': 'forecast', 'prediction': 'forecast',
}


def _canonical(value, table, what):
    key = str(value).strip().lower().replace('-', '_').replace(' ', '_')
    if key not in table:
        names = sorted({v for v in table.values() if v is not None})
        raise ValueError(f"Unknown {what} {value!r}; use one of {names}" + (" or None" if None in table.values() else ""))
    return table[key]


def canonical_encoding(name):
    """'binary threshold', 'macro-pixel', 'byte-to-bit', ... -> 'binary_threshold', 'macro_pixel', 'byte2bit', 'PWM' or None."""
    return None if name is None else _canonical(name, _ENCODINGS, 'encoding_method')


def encoding_cell(encoding, macro_pixel_size=4):
    """Mirrors (rows, cols) that one image pixel occupies on the DMD."""
    if encoding == 'macro_pixel':
        return (int(macro_pixel_size), int(macro_pixel_size))
    if encoding == 'byte2bit':
        return (1, 8)
    return (1, 1)


def bayer_matrix(n):
    """n x n dispersed-dot (Bayer) order of the mirrors of a macro-pixel, values 0 ... n^2 - 1 (n a power of two)."""
    m = np.array([[0]])
    while m.shape[0] < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return m


def random_macro_rank(rows, cols, n, rng):
    """(rows, cols, n, n): an independent random order of the n x n mirrors of every pixel."""
    return rng.random((rows, cols, n * n)).argsort(-1).argsort(-1).reshape(rows, cols, n, n)


def encode_binary_threshold(img, threshold=0.5):
    """
    (..., h, w) -> (..., h, w) bool: one mirror per pixel, ON where the value exceeds `threshold`
    (a number, or the 'median' / 'mean' of each image).
    """
    img = np.asarray(img)
    if isinstance(threshold, str):
        stat = {'median': np.median, 'mean': np.mean}[threshold.lower()]
        threshold = stat(img, axis=(-2, -1), keepdims=True)
    return img > threshold


def encode_macro_pixel(img, n=4, rank=None):
    """
    (..., h, w) values in [0, 1] -> (..., n h, n w) bool: an n x n block of mirrors per pixel, of which
    k = round(v n^2) are ON in the order `rank`, (n, n) or (h, w, n, n) (default: dispersed Bayer order).
    The fraction of ON mirrors is the grey level: n^2 + 1 levels.
    """
    img = np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0)
    *lead, h, w = img.shape
    k = np.rint(img * (n * n)).astype(np.int32)
    rank = bayer_matrix(n) if rank is None else rank
    on = rank < k[..., None, None]                                  # (..., h, w, n, n)
    return np.moveaxis(on, -2, -3).reshape(*lead, h * n, w * n)     # (..., h, n, w, n) -> (..., n h, n w)


def encode_byte2bit(img):
    """
    (..., h, w) values in [0, 1] -> (..., h, 8 w) bool: the 8 bits of round(255 v) on 8 adjacent mirrors of a
    row, most significant bit first. np.packbits(pattern, axis=-1) gives the bytes back: this is the layout in
    which the DMD stores binary data (ALP_DATA_BINARY_TOPDOWN, bit 7 = leftmost mirror).
    """
    b = np.rint(np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0) * 255).astype(np.uint8)
    *lead, h, w = b.shape
    return np.unpackbits(b[..., None], axis=-1).reshape(*lead, h, 8 * w).view(bool)


def resample(img, shape):
    """
    Resamples images (..., h, w) to shape (rows, cols), one axis at a time: area averaging where an axis
    shrinks, nearest neighbour where it grows (each pixel becomes a block of mirrors, as in encode_dmd.py).
    """
    img = np.asarray(img, dtype=np.float32)
    rows, cols = int(shape[0]), int(shape[1])
    *lead, h, w = img.shape
    if (h, w) == (rows, cols):
        return img
    flat = img.reshape(-1, h, w)
    out = np.empty((flat.shape[0], rows, cols), dtype=np.float32)
    for i in range(flat.shape[0]):
        out[i] = _resample_2d(flat[i], rows, cols)
    return out.reshape(*lead, rows, cols)


def _resample_2d(im, rows, cols):
    for axis, n in ((0, rows), (1, cols)):
        size = im.shape[axis]
        if n == size:
            continue
        if cv2 is not None:
            dsize = (im.shape[1], n) if axis == 0 else (n, im.shape[0])        # OpenCV takes (width, height)
            im = cv2.resize(np.ascontiguousarray(im), dsize,
                            interpolation=cv2.INTER_AREA if n < size else cv2.INTER_NEAREST)
            im = im.reshape((n, -1) if axis == 0 else (-1, n))
        elif n > size:
            im = np.take(im, np.minimum(np.arange(n) * size // n, size - 1), axis=axis)
        else:
            factors = [1.0, 1.0]
            factors[axis] = n / size
            im = zoom(im, factors, order=1)
    return im


def grid_shape(n):
    """(rows, cols) with rows * cols = n, as square as possible: 1600 -> (40, 40), 1000 -> (25, 40)."""
    n = int(n)
    for rows in range(int(np.sqrt(n)), 0, -1):
        if n % rows == 0:
            return (rows, n // rows)
    raise ValueError("n must be a positive integer")


def _minmax(img):
    """Min-max scaling of every image (..., h, w) to [0, 1]."""
    lo = img.min(axis=(-2, -1), keepdims=True)
    hi = img.max(axis=(-2, -1), keepdims=True)
    return (img - lo) / np.maximum(hi - lo, 1e-12)


def _gaussian(random_state, shape, std, dtype=np.float64, chunk=2 ** 24):
    """Normal random matrix drawn block of rows by block of rows: the numbers of one call, with less memory."""
    out = np.empty(shape, dtype=dtype)
    rows = max(1, chunk // max(1, shape[1]))
    for i in range(0, shape[0], rows):
        out[i:i + rows] = random_state.normal(loc=0., scale=std, size=(min(rows, shape[0] - i), shape[1]))
    return out


def _pixel_bits(pixel_format):
    """Bits per pixel of a camera pixel format ('Mono8' -> 8, 'Mono12p' -> 12)."""
    match = re.search(r'(\d+)', str(pixel_format))
    return int(match.group(1)) if match else 8


# =====================================================================================================
# Hardware: Vialux DMD (ALP-4.x API, ALP4lib) and Basler camera (pylon, pypylon)
# =====================================================================================================
def _set_camera_value(cam, names, value):
    """Sets the first camera feature of `names` that exists, clipped to its range; returns (name, value set)."""
    for name in names:
        try:
            node = getattr(cam, name)
            lo, hi = node.Min, node.Max
        except Exception:
            continue
        v = min(max(value, lo), hi)
        v = int(round(v)) if isinstance(lo, (int, np.integer)) and not isinstance(lo, bool) else float(v)
        try:
            node.Value = v
            return name, v
        except Exception:
            continue
    return None, None


def _set_camera_int(node, value):
    """Sets an integer camera feature to the nearest allowed value at or below `value` (range and increment)."""
    try:
        inc = max(1, int(node.Inc))
    except Exception:
        inc = 1
    node.Value = int(min(max(int(value) // inc * inc, node.Min), node.Max))
    return int(node.Value)


class OpticalSetup:
    """
    The DMD and the camera of the optical reservoir, opened once and then used for one projection per step.

    capture(dmd_data) uploads one DMD picture, shows it and returns the camera frame of the fibre output.

    cam_trigger 'hardware' (default, as in the previous experiments): the DMD's sync output is wired to the
        camera input Line1. The DMD shows the picture once (AlpProjStart) and its sync pulse starts the exposure.
    cam_trigger 'software': the DMD shows the picture continuously while the camera is triggered by software.

    Every frame is fetched with RetrieveResult, which waits for the frame of this picture, so a frame is never
    the one of the previous picture; frames that arrive without a picture are discarded before each step.
    Use as a context manager, or call open() and close(); close() is safe to call more than once.
    """

    def __init__(self, width_dmd=1024, height_dmd=768, framerate=1000, bitdepth=1,
                 width_cam=64, height_cam=64, cam_offset=None, cam_bitdepth='Mono8', cam_exposure=500,
                 cam_gain=0.0, trigger='hardware', alp_version='4.3', alp_lib_dir=None, timeout_ms=None,
                 verbose=True):
        self.width_dmd, self.height_dmd = int(width_dmd), int(height_dmd)
        self.framerate = float(framerate)
        self.bitdepth = int(bitdepth)
        self.width_cam, self.height_cam = int(width_cam), int(height_cam)
        self.cam_offset = cam_offset
        self.cam_bitdepth = cam_bitdepth
        self.cam_exposure = float(cam_exposure)
        self.cam_gain = cam_gain
        self.trigger = str(trigger).lower()
        if self.trigger not in ('hardware', 'software'):
            raise ValueError("cam_trigger must be 'hardware' (DMD sync output -> camera Line1) or 'software'.")
        self.alp_version, self.alp_lib_dir = alp_version, alp_lib_dir
        self.picture_time_us = int(1.0 / self.framerate * 1000000)        # DMD picture time, us
        self.timeout_ms = int(timeout_ms) if timeout_ms else \
            int(1000 + 5 * (self.picture_time_us + self.cam_exposure) / 1000)
        self.settle_s = 0.002                                             # software trigger: DMD on before exposure
        self.verbose = verbose
        self.dmd = self.cam = None
        self.dmd_shape = (self.height_dmd, self.width_dmd)
        self.cam_model, self.roi_size, self.roi_offset = None, None, None
        self.n_frames = self.n_stale = 0

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()
        return False

    def open(self):
        """Initialises the DMD and the camera; releases both if either fails."""
        try:
            self._open_dmd()
            self._open_camera()
        except BaseException:
            self.close()
            raise
        if self.verbose:
            print(f"Optical setup ready: DMD {self.dmd_shape[1]} x {self.dmd_shape[0]} mirrors, picture time "
                  f"{self.picture_time_us} us; camera {self.cam_model}, {self.roi_size[0]} x {self.roi_size[1]} px "
                  f"at offset {self.roi_offset}, exposure {self.cam_exposure:g} us, {self.trigger} trigger.")
        return self

    def _open_dmd(self):
        try:
            import ALP4 as alp
        except ImportError as err:
            raise ImportError("testing_mode='optical' needs ALP4lib (pip install ALP4lib) and the Vialux "
                              "ALP-4 driver.") from err
        self._alp = alp
        dmd = alp.ALP4(version=self.alp_version, libDir=self.alp_lib_dir)
        dmd.Initialize()
        self.dmd = dmd
        if self.verbose:
            try:
                print("Operating DMD type: " + str(dmd.DevInquire(alp.ALP_DEV_DMDTYPE)))
            except Exception:
                pass
        size = (int(getattr(dmd, 'nSizeY', self.height_dmd)), int(getattr(dmd, 'nSizeX', self.width_dmd)))
        if size != (self.height_dmd, self.width_dmd):
            warnings.warn(f"The DMD has {size[1]} x {size[0]} mirrors, not width_dmd x height_dmd = "
                          f"{self.width_dmd} x {self.height_dmd}; the patterns use the size of the DMD.")
        self.dmd_shape = size
        dmd.SeqAlloc(nbImg=1, bitDepth=self.bitdepth)          # one picture, uploaded again at every step
        if self.bitdepth == 1:                                  # packed binary: 8 mirrors per byte, top row first
            dmd.SeqControl(alp.ALP_DATA_FORMAT, alp.ALP_DATA_BINARY_TOPDOWN)
            dmd.SeqControl(alp.ALP_BITNUM, 1)
            dmd.SeqControl(alp.ALP_BIN_MODE, alp.ALP_DEFAULT)
        else:                                                   # 8-bit grey levels (PWM), one byte per mirror
            dmd.SeqControl(alp.ALP_DATA_FORMAT, alp.ALP_DATA_MSB_ALIGN)
            dmd.SeqControl(alp.ALP_BITNUM, 8)
        dmd.SetTiming(pictureTime=self.picture_time_us)

    def _open_camera(self):
        try:
            from pypylon import pylon
        except ImportError as err:
            raise ImportError("testing_mode='optical' needs pypylon (pip install pypylon).") from err
        self._pylon = pylon
        cam = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
        cam.Open()
        self.cam = cam
        self.cam_model = cam.GetDeviceInfo().GetModelName()
        try:                                                    # clean power-up state
            cam.UserSetSelector.Value = "Default"
            cam.UserSetLoad.Execute()
        except Exception:
            warnings.warn("Could not load the camera's default user set; using its current settings.")
        cam.OffsetX.Value = cam.OffsetX.Min                     # offsets first, so that any ROI size is allowed
        cam.OffsetY.Value = cam.OffsetY.Min
        self.roi_size = (_set_camera_int(cam.Width, self.width_cam), _set_camera_int(cam.Height, self.height_cam))
        if self.roi_size != (self.width_cam, self.height_cam):
            warnings.warn(f"Camera ROI set to {self.roi_size[0]} x {self.roi_size[1]} px (requested "
                          f"{self.width_cam} x {self.height_cam}); frames are resized to the state grid.")
        self.roi_offset = self._roi_offset(cam)
        cam.OffsetX.Value = self.roi_offset[0]
        cam.OffsetY.Value = self.roi_offset[1]
        cam.PixelFormat.Value = self.cam_bitdepth
        _set_camera_value(cam, ('Gain', 'GainRaw'), self.cam_gain)
        name, exposure = _set_camera_value(cam, ('ExposureTime', 'ExposureTimeAbs'), self.cam_exposure)
        if name is None:
            warnings.warn("Could not set the camera exposure time.")
        elif abs(exposure - self.cam_exposure) > 1:
            warnings.warn(f"Camera exposure set to {exposure} us (requested {self.cam_exposure:g} us).")
        self._configure_trigger(cam)
        if self.verbose:
            try:
                print("The resulting frame rate is: " + str(cam.ResultingFrameRate.Value))
            except Exception:
                pass
        cam.StartGrabbing(pylon.GrabStrategy_OneByOne)          # waits for one trigger per DMD picture

    def _roi_offset(self, cam):
        """(OffsetX, OffsetY): cam_offset, or the ROI centred on the sensor; multiples of the offset increment."""
        def value(name, default):
            try:
                return int(getattr(cam, name).Value)
            except Exception:
                return default

        if self.cam_offset is None:
            sensor = (value('SensorWidth', value('WidthMax', 640)), value('SensorHeight', value('HeightMax', 480)))
            want = ((sensor[0] - self.roi_size[0]) // 2, (sensor[1] - self.roi_size[1]) // 2)
        else:
            want = tuple(int(v) for v in self.cam_offset)
        offset = []
        for name, v in zip(('OffsetX', 'OffsetY'), want):
            node = getattr(cam, name)
            try:
                inc = max(1, int(node.Inc))
            except Exception:
                inc = 1
            offset.append(int(min(max(v // inc * inc, node.Min), node.Max)))
        return tuple(offset)

    def _configure_trigger(self, cam):
        cam.TriggerSelector.Value = "FrameStart"
        if self.trigger == 'hardware':
            try:                                                # Line1 is an input; fixed on some models
                cam.LineSelector.Value = "Line1"
                cam.LineMode.Value = "Input"
            except Exception:
                pass
            cam.TriggerSource.Value = "Line1"
            cam.TriggerActivation.Value = "RisingEdge"
        else:
            cam.TriggerSource.Value = "Software"
        cam.TriggerMode.Value = "On"

    def capture(self, dmd_data):
        """Shows one DMD picture (1-D uint8 array in the data format of the sequence) and returns the camera frame."""
        if self.dmd is None or self.cam is None:
            raise RuntimeError("The optical setup is not open.")
        self._discard_stale_frames()
        self.dmd.SeqPut(imgData=dmd_data, PicOffset=0, PicLoad=1)
        if self.trigger == 'hardware':
            self.dmd.Run(loop=False)                            # one picture: its sync pulse triggers one exposure
            try:
                frame = self._retrieve()
            finally:
                self.dmd.Wait()
        else:
            self.dmd.Run(loop=True)                             # the picture stays on while the camera exposes
            try:
                time.sleep(self.settle_s)
                self.cam.WaitForFrameTriggerReady(self.timeout_ms, self._pylon.TimeoutHandling_ThrowException)
                self.cam.ExecuteSoftwareTrigger()
                frame = self._retrieve()
            finally:
                self.dmd.Halt()
        self.n_frames += 1
        return frame

    def _retrieve(self):
        try:
            res = self.cam.RetrieveResult(self.timeout_ms, self._pylon.TimeoutHandling_ThrowException)
        except Exception as err:
            hint = ("check that the DMD sync output is wired to camera input Line1, or use cam_trigger='software'"
                    if self.trigger == 'hardware' else "check the camera connection and settings")
            raise RuntimeError(f"No camera frame within {self.timeout_ms} ms: {hint}.") from err
        try:
            if not res.GrabSucceeded():
                raise RuntimeError(f"Camera grab failed: {res.GetErrorDescription()}")
            return np.array(res.Array, copy=True)
        finally:
            res.Release()

    def _discard_stale_frames(self):
        """Removes frames that arrived without a DMD picture (e.g. a spurious trigger) from the output queue."""
        while True:
            res = self.cam.RetrieveResult(0, self._pylon.TimeoutHandling_Return)
            valid = res.IsValid()
            res.Release()
            if not valid:
                return
            self.n_stale += 1
            if self.n_stale == 1:
                warnings.warn("The camera delivered a frame without a DMD picture (spurious trigger?); such "
                              "frames are discarded before every step.")

    def close(self):
        """Stops and releases the camera and the DMD (safe to call more than once)."""
        cam, self.cam = self.cam, None
        if cam is not None:
            for step in (cam.StopGrabbing, lambda: setattr(cam.TriggerMode, 'Value', 'Off'), cam.Close):
                try:
                    step()
                except Exception:
                    pass
        dmd, self.dmd = self.dmd, None
        if dmd is not None:
            for step in (dmd.Halt, dmd.FreeSeq, dmd.Free):
                try:
                    step()
                except Exception:
                    pass
        if self.verbose and (cam is not None or dmd is not None):
            print(f"Optical setup closed ({self.n_frames} frames captured).")


# =====================================================================================================
# Reservoir
# =====================================================================================================
class Reservoir(BaseEstimator):
    """
    Reservoir computer for sequences of frames: classification, clustering or forecasting, simulated or on
    the optical setup (see the module docstring).

    Main parameters
    ---------------
    mode : 'supervised' (classification), 'unsupervised' (clustering) or 'forecast'
    n_res : number of reservoir nodes (camera pixels in optical mode). The state is encoded as an image of
        grid_shape(n_res) pixels (1600 -> 40 x 40, 1000 -> 25 x 40), or of the camera ROI in optical mode.
    testing_mode : 'naive_TM', 'digital_twin' or 'optical'
    encoding_method : 'binary_threshold', 'macro_pixel', 'byte2bit', 'PWM' or None (analog, simulation only)
    threshold : input threshold of 'binary_threshold', as a fraction of full scale (or 'median' / 'mean')
    macro_pixel_size, macro_pixel_fill : N of 'macro_pixel', and the order in which the N x N mirrors turn ON,
        'bayer' (dispersed) or 'random' (a fixed random order per pixel)
    leak_rate : weight a of the previous state (the paper's gamma = 1 - a)
    input_shape : (rows, cols) of a frame when frames are given flattened, (n, T, rows * cols); default square
    input_size : (rows, cols), or an int, to which frames are resampled before they are encoded in naive_TM and
        digital_twin (smaller matrices); None keeps the frame size. In optical mode a frame is always
        resampled to fill its half of the DMD.
    input_scale, res_scale : std of W_in and W_res (naive_TM) times sqrt(number of encoded values);
        res_scale=None uses input_scale
    bias_scale : std of the bias b (naive_TM); None: 1 in forecast mode, 0 otherwise
    activation_fun, activation_param : activation f of naive_TM (default None: identity)
    n_roi : number of final states read out (classification and clustering)
    train_method, train_alpha : readout and its regularisation. Classification: 'Ridge', 'SGD', 'LR'
        (C = train_alpha) or 'Perceptron'; clustering: 'KMeans' or 'GMM' (n_clusters); forecast: 'ridge',
        'explicit', 'explicit_sklearn', 'sgd' or 'ridge_parallel'
    random_state : seed of all random numbers (weights, initial states, twin transmission matrix)

    Forecast mode (as reservoir_estimator_2D_pred_v2.py)
    ----------------------------------------------------
    scale_input_MinMax, input_standardize : preprocessing of the frames, in fit and predict_and_score
    scale_output_MinMax, output_standardize : stored for the notebooks; the readout learns the preprocessed
        input frames
    forget : number of initial training states left out of the readout training
    rec_pred_steps : frames forecast per run, in closed loop (every forecast frame is the next input)
    parallel_test_runs : number of forecast runs; run r starts after test frame forget + r, where
        predict_and_score sets forget = n_test_frames - rec_pred_steps - parallel_test_runs

    Optical mode (DMD + multimode fibre + camera)
    ---------------------------------------------
    framerate : DMD pictures per second (picture time 1e6 / framerate us; 'PWM' needs a longer picture time)
    width_dmd, height_dmd : size of the DMD (replaced by the size the device reports)
    dmd_layout : 'left-right' (input on the left half of the DMD, state on the right) or 'top-bottom'
    dmd_invert : invert the mirrors before the upload (the fibre receives the light of the OFF mirrors), as
        the previous optical code did for byte2bit and PWM (encode_dmd.py); False if the fibre collects the
        light of the ON mirrors
    width_cam, height_cam, cam_offset : camera region of interest; cam_offset = (OffsetX, OffsetY) in pixels, None
        centres it on the sensor. Frames are resized to the state grid if width_cam x height_cam != n_res.
    cam_bitdepth, cam_exposure, cam_gain : pixel format, exposure time (us) and gain (Gain in dB, or GainRaw on
        older cameras)
    cam_trigger : 'hardware' (DMD sync output -> camera Line1) or 'software'
    cam_normalize : 'max' (every frame divided by its maximum, as before), 'full_scale' or None
    alp_version, alp_lib_dir : Vialux ALP API version and folder (None: from the Windows registry)
    dmd_bitdepth : kept for compatibility; the DMD bit depth follows the encoding (8 for 'PWM', else 1)

    Digital twin
    ------------
    fiber_core_um, fiber_NA, wavelength_nm : the fibre; it guides round(V^2 / 2) modes
    """

    def __init__(self, mode='supervised', n_clusters=2,
                 n_res=4096, input_scale=1.0, res_scale=None, bias_scale=None,
                 testing_mode='naive_TM', encoding_method='byte2bit',
                 threshold=0.5, macro_pixel_size=4, macro_pixel_fill='bayer',
                 input_shape=None, input_size=None, n_roi=1,
                 input_standardize=False, output_standardize=False,
                 scale_input_MinMax=False, scale_output_MinMax=False,
                 forget=100, parallel_test_runs=1, rec_pred_steps=1,
                 framerate=1000, width_dmd=1024, height_dmd=768, dmd_bitdepth=1,
                 dmd_layout='left-right', dmd_invert=True, alp_version='4.3', alp_lib_dir=None,
                 width_cam=64, height_cam=64, cam_offset=None, cam_bitdepth="Mono8", cam_exposure=500,
                 cam_gain=0.0, cam_trigger='hardware', cam_normalize='max',
                 fiber_core_um=105.0, fiber_NA=0.22, wavelength_nm=488.0,
                 activation_fun=None, activation_param=None, leak_rate=0.1,
                 train_method='Ridge', train_alpha=1e1,
                 random_state=42, save=0, verbose=False):
        self.mode = mode
        self.n_clusters = n_clusters
        self.n_res = n_res
        self.input_scale = input_scale
        self.res_scale = res_scale
        self.bias_scale = bias_scale
        self.testing_mode = testing_mode
        self.encoding_method = encoding_method
        self.threshold = threshold
        self.macro_pixel_size = macro_pixel_size
        self.macro_pixel_fill = macro_pixel_fill
        self.input_shape = input_shape
        self.input_size = input_size
        self.n_roi = n_roi
        # forecasting
        self.input_standardize = input_standardize
        self.output_standardize = output_standardize
        self.scale_input_MinMax = scale_input_MinMax
        self.scale_output_MinMax = scale_output_MinMax
        self.forget = forget
        self.parallel_test_runs = parallel_test_runs
        self.rec_pred_steps = rec_pred_steps
        # hardware
        self.framerate = framerate
        self.width_dmd = width_dmd
        self.height_dmd = height_dmd
        self.dmd_bitdepth = dmd_bitdepth
        self.dmd_layout = dmd_layout
        self.dmd_invert = dmd_invert
        self.alp_version = alp_version
        self.alp_lib_dir = alp_lib_dir
        self.width_cam = width_cam
        self.height_cam = height_cam
        self.cam_offset = cam_offset
        self.cam_bitdepth = cam_bitdepth
        self.cam_exposure = cam_exposure
        self.cam_gain = cam_gain
        self.cam_trigger = cam_trigger
        self.cam_normalize = cam_normalize
        # digital twin
        self.fiber_core_um = fiber_core_um
        self.fiber_NA = fiber_NA
        self.wavelength_nm = wavelength_nm
        # dynamics and readout
        self.activation_fun = activation_fun
        self.activation_param = activation_param
        self.leak_rate = leak_rate
        self.train_method = train_method
        self.train_alpha = train_alpha
        self.random_state = check_random_state(random_state)
        self.save = save
        self.verbose = verbose

        self.nn_res = int(np.sqrt(n_res))           # side of a square reservoir (kept for compatibility)
        self.input_dim = None
        self.input_w = None
        self.res_w = None
        self.bias_vec = None
        self.output_w = None
        self.state = None
        self.res_states = None
        self.fit_score = None
        self.init_timer = None
        self.iterate_timer = None
        self.train_timer = None
        self.clf = None
        self.labels_cluster = None
        self.y_score = None
        self.activation_param1 = None               # set by activation_fun='intensity_in_tanh'
        self.activation_param2 = None
        self._optics = None

    # ------------------------------------------------------------------------------------- configuration
    def _configure(self, input_data):
        """Checks the settings and derives the geometry of frames, states and mirror patterns from the data."""
        self.mode_ = _canonical(self.mode, _MODES, 'mode')
        self.testing_mode_ = _canonical(self.testing_mode, _TESTING_MODES, 'testing_mode')
        self.encoding_ = canonical_encoding(self.encoding_method)
        if self.testing_mode_ == 'optical' and self.encoding_ is None:
            raise ValueError("The DMD only shows binary patterns: in optical mode use encoding_method="
                             "'binary_threshold', 'macro_pixel', 'byte2bit' or 'PWM'.")
        if self.encoding_ == 'macro_pixel':
            n = int(self.macro_pixel_size)
            fill = str(self.macro_pixel_fill).lower()
            if n < 1:
                raise ValueError("macro_pixel_size must be at least 1.")
            if fill not in ('bayer', 'random'):
                raise ValueError("macro_pixel_fill must be 'bayer' or 'random'.")
            if fill == 'bayer' and n & (n - 1):
                raise ValueError("The Bayer order needs macro_pixel_size to be a power of two; "
                                 "use macro_pixel_fill='random' for other sizes.")
        if isinstance(self.threshold, str) and self.threshold.lower() not in ('median', 'mean'):
            raise ValueError("threshold must be a number, 'median' or 'mean'.")
        if str(self.dmd_layout).lower().replace('_', '-') not in ('left-right', 'top-bottom'):
            raise ValueError("dmd_layout must be 'left-right' or 'top-bottom'.")
        if not 0 <= self.leak_rate <= 1:
            raise ValueError("leak_rate must be between 0 and 1.")
        self.cell_ = encoding_cell(self.encoding_, self.macro_pixel_size)
        if self.encoding_ is not None and np.size(input_data) and \
                (np.max(input_data) > 1 or np.min(input_data) < 0):
            warnings.warn("The input frames exceed [0, 1]: the encodings clip them to [0, 1] (scale the data first, "
                          "e.g. with scale_input_MinMax=(0, 1)).")

        self.frame_shape_ = self._frame_shape(input_data)
        self.input_dim = int(np.prod(self.frame_shape_))
        self.nn_input = int(np.sqrt(self.input_dim))
        if self.testing_mode_ == 'optical':
            self.enc_frame_shape_ = self.frame_shape_              # resampled to fill its half of the DMD
            cam = (int(self.height_cam), int(self.width_cam))
            if cam[0] * cam[1] == self.n_res:
                self.res_shape_ = cam
            else:
                self.res_shape_ = grid_shape(self.n_res)
                warnings.warn(f"n_res = {self.n_res} differs from the camera ROI ({cam[0]} x {cam[1]} px): every "
                              f"camera frame is resized to the state grid of {self.res_shape_[0]} x "
                              f"{self.res_shape_[1]} px.")
        else:
            self.res_shape_ = grid_shape(self.n_res)
            if self.input_size is None:
                self.enc_frame_shape_ = self.frame_shape_
            elif np.isscalar(self.input_size):
                self.enc_frame_shape_ = (int(self.input_size), int(self.input_size))
            else:
                self.enc_frame_shape_ = tuple(int(v) for v in self.input_size)
        ch, cw = self.cell_
        self.n_input_mirrors_ = int(np.prod(self.enc_frame_shape_)) * ch * cw     # encoded input values (simulation)
        self.n_state_mirrors_ = int(self.n_res) * ch * cw                          # encoded state values
        self.res_scale_ = self.input_scale if self.res_scale is None else self.res_scale
        self.bias_scale_ = (1.0 if self.mode_ == 'forecast' else 0.0) if self.bias_scale is None else self.bias_scale
        self.dmd_shape_ = self._optics.dmd_shape if self._optics is not None \
            else (int(self.height_dmd), int(self.width_dmd))
        self._rank_cache = {}

    def _frame_shape(self, input_data):
        shape = np.shape(input_data)
        if len(shape) == 4:
            return (int(shape[2]), int(shape[3]))
        if len(shape) != 3:
            raise ValueError("Input data must have shape (n_sequences, T, rows, cols) or (n_sequences, T, rows * cols).")
        d = int(shape[2])
        if self.input_shape is not None:
            rows, cols = (int(v) for v in self.input_shape)
            if rows * cols != d:
                raise ValueError(f"input_shape {tuple(self.input_shape)} does not match {d} values per frame.")
            return (rows, cols)
        side = int(round(np.sqrt(d)))
        if side * side != d:
            raise ValueError(f"Frames of {d} values are not square: pass input_shape=(rows, cols).")
        return (side, side)

    def _frames(self, input_data):
        """Input as an (n_sequences, T, rows, cols) array."""
        data = np.asarray(input_data)
        rows, cols = self.frame_shape_
        if data.ndim == 3 and data.shape[-1] == rows * cols:
            return data.reshape(data.shape[0], data.shape[1], rows, cols)
        if data.ndim == 4 and tuple(data.shape[-2:]) == (rows, cols):
            return data
        raise ValueError(f"Expected frames of {rows} x {cols} pixels; got input of shape {data.shape}.")

    def initialize(self):
        """
        Draws the random weights of the simulation: W_in, W_res and the bias (naive_TM), or the transmission
        matrix of the fibre (digital_twin). Optical mode has no weights: the fibre is the reservoir.
        """
        rs = self.random_state
        if self.testing_mode_ == 'naive_TM':
            dtype = np.float64 if self.encoding_ is None else np.float32
            # drawn in the order of reservoir_estimator_2D_pred_v2 (bias, W_in, W_res): the same numbers for one seed
            self.bias_vec = (rs.normal(loc=0., scale=1, size=(1, self.n_res)) * self.bias_scale_).astype(dtype)
            self.input_w = _gaussian(rs, (self.n_res, self.n_input_mirrors_),
                                     self.input_scale / np.sqrt(self.n_input_mirrors_), dtype)
            self.res_w = _gaussian(rs, (self.n_res, self.n_state_mirrors_),
                                   self.res_scale_ / np.sqrt(self.n_state_mirrors_), dtype)
        elif self.testing_mode_ == 'digital_twin':
            self._init_digital_twin(rs)
        self._rank_seed = None
        if self.encoding_ == 'macro_pixel' and str(self.macro_pixel_fill).lower() == 'random':
            self._rank_seed = int(rs.randint(2 ** 31 - 1))
        self._rank_cache = {}
        if self.verbose:
            self._print_geometry()

    def _print_geometry(self):
        enc = self.encoding_ or 'None (analog)'
        fr, st = self.frame_shape_, self.res_shape_
        if self.testing_mode_ == 'optical':
            print(f"Optical reservoir: input frame {fr[0]} x {fr[1]} px and state {st[0]} x {st[1]} px shown on the "
                  f"DMD ({self.dmd_layout}), encoding {enc}, leak rate {self.leak_rate}.")
        elif self.verbose >= 2:
            ef = self.enc_frame_shape_
            print(f"{self.testing_mode_}: input frame {fr[0]} x {fr[1]} px" +
                  (f" (resampled to {ef[0]} x {ef[1]})" if ef != fr else "") +
                  f" -> {self.n_input_mirrors_} values, state {st[0]} x {st[1]} -> {self.n_state_mirrors_} values, "
                  f"encoding {enc}.")

    def _init_digital_twin(self, rs):
        """
        Random transmission matrix of the fibre from the DMD mirrors (encoded input and state side by side) to
        the n_res camera pixels, of rank min(guided modes, n_res): complex Gaussian coupling of the mirrors to
        the modes (mode mixing included), and, with fewer modes than camera pixels, of the modes to the pixels.
        """
        v_number = np.pi * self.fiber_core_um / (self.wavelength_nm * 1e-3) * self.fiber_NA
        self.n_modes_ = max(1, int(round(v_number ** 2 / 2)))           # guided modes of a step-index fibre
        n_mirrors = self.n_input_mirrors_ + self.n_state_mirrors_
        m = min(self.n_modes_, int(self.n_res), n_mirrors)
        n_bytes = 8 * m * n_mirrors + (8 * int(self.n_res) * m if m < self.n_res else 0)
        if n_bytes > 2 ** 31:
            warnings.warn(f"The digital twin's transmission matrix needs {n_bytes / 2 ** 30:.1f} GB; reduce it with "
                          f"input_size, a smaller macro_pixel_size or a smaller n_res.")
        std = np.sqrt(0.5 / n_mirrors)                  # complex entries of variance 1 / n_mirrors
        self.twin_in_ = [_gaussian(rs, (m, self.n_input_mirrors_), std, np.float32) for _ in range(2)]
        self.twin_state_ = [_gaussian(rs, (m, self.n_state_mirrors_), std, np.float32) for _ in range(2)]
        if m < self.n_res:
            re_im = [_gaussian(rs, (int(self.n_res), m), np.sqrt(0.5 / m), np.float32) for _ in range(2)]
            self.twin_out_ = (re_im[0] + 1j * re_im[1]).astype(np.complex64)
        else:
            self.twin_out_ = None

    def reset_state(self, n_sequences=1):
        """
        New random states, one row per sequence: N(0, 1) for naive_TM forecasting (as
        reservoir_estimator_2D_pred_v2), otherwise uniform in [0, 1), a random image the DMD can show.
        """
        if getattr(self, 'mode_', None) == 'forecast' and getattr(self, 'testing_mode_', None) == 'naive_TM':
            self.state = self.random_state.normal(loc=0., scale=1, size=(n_sequences, self.n_res))
        else:
            self.state = self.random_state.uniform(low=0.0, high=1.0, size=(n_sequences, self.n_res))
        return self.state

    # ----------------------------------------------------------------------------------- reservoir dynamics
    def iterate(self, input_data, initial_state=None):
        """
        Runs the reservoir over sequences of frames and returns the state after every frame.

        input_data : (n_sequences, T, rows, cols) or (n_sequences, T, rows * cols) frames in [0, 1]. A 2-D array
            (n_sequences, rows * cols) is one step of every sequence, continuing from the current states
            (closed-loop forecasting); its states are returned as (n_sequences, n_res).
        initial_state : (n_sequences, n_res) states before the first frame. None draws new random states, or for
            2-D input continues from self.state.
        returns : (n_sequences, T, n_res) float32 states.

        Every sequence updates only its own state, so test sequences and parallel forecast runs stay
        independent. The last states are kept in self.state.
        """
        data = np.asarray(input_data)
        single_step = data.ndim == 2
        frames = self._frames(data[:, None] if single_step else data)
        n = frames.shape[0]
        if initial_state is None:
            x = self.state if single_step else self.reset_state(n)
        else:
            x = initial_state
        x = np.array(x, copy=True)
        if x.shape != (n, self.n_res):
            raise ValueError(f"Expected initial states of shape {(n, self.n_res)}, got {x.shape}.")
        runner = {'naive_TM': self._iterate_naive_tm, 'digital_twin': self._iterate_digital_twin,
                  'optical': self._iterate_optical}[self.testing_mode_]
        states = runner(frames, x)
        self.state = states[:, -1].copy()
        return states[:, 0] if single_step else states

    def _steps(self, n_steps, desc='reservoir construction'):
        return tqdm(range(n_steps), desc=desc) if self.verbose and n_steps > 1 else range(n_steps)

    def _iterate_naive_tm(self, U, x):
        n, T = U.shape[:2]
        a, f = self.leak_rate, self.activation()
        drive, = self._project_inputs(U, [self.input_w])            # W_in e(u_t) of every frame, (n, T, n_res)
        states = np.empty((n, T, self.n_res), dtype=np.float32)
        for t in self._steps(T):
            recurrent = self._encode_state(x, self.res_w.dtype) @ self.res_w.T
            x = (1 - a) * f(drive[:, t] + recurrent) + a * x + self.bias_vec
            states[:, t] = x
        return states

    def _iterate_digital_twin(self, U, x):
        n, T = U.shape[:2]
        a = self.leak_rate
        in_re, in_im = self._project_inputs(U, self.twin_in_)      # light of the input frame, coupled to the modes
        st_re, st_im = self.twin_state_
        states = np.empty((n, T, self.n_res), dtype=np.float32)
        for t in self._steps(T):
            e = self._encode_state(x, np.float32)
            field = (in_re[:, t] + e @ st_re.T) + 1j * (in_im[:, t] + e @ st_im.T)   # input + state light, coherent
            if self.twin_out_ is not None:
                field = field.astype(np.complex64) @ self.twin_out_.T
            x = (1 - a) * self._twin_camera(field.real ** 2 + field.imag ** 2) + a * x
            states[:, t] = x
        return states

    def _iterate_optical(self, U, x):
        if self._optics is None:
            raise RuntimeError("The optical setup is not open: fit / predict_and_score open it, or call open_hardware().")
        n, T = U.shape[:2]
        a = self.leak_rate
        x = x.astype(np.float64)
        states = np.empty((n, T, self.n_res), dtype=np.float32)
        progress = tqdm(total=n * T, desc='reservoir construction (DMD + camera)') if self.verbose and T > 1 else None
        try:
            for i in range(n):
                for t in range(T):
                    pattern = self._compose_pattern(U[i, t], x[i])        # input and state, encoded, side by side
                    frame = self._optics.capture(self._dmd_bytes(pattern))   # speckle at the fibre output
                    x[i] = (1 - a) * self._camera_state(frame) + a * x[i]
                    states[i, t] = x[i]
                    if progress is not None:
                        progress.update()
        finally:
            if progress is not None:
                progress.close()
        if n * T:
            self.last_pattern_, self.last_frame_ = pattern, frame
        return states

    def _project_inputs(self, U, matrices):
        """M e(u) for every frame u of U (n, T, rows, cols) and every matrix M: arrays (n, T, M.shape[0])."""
        n, T = U.shape[:2]
        frames = U.reshape(n * T, *U.shape[2:])
        dtype = matrices[0].dtype
        outs = [np.empty((n * T, M.shape[0]), dtype=dtype) for M in matrices]
        batch = max(1, int(2 ** 28 // (8 * max(1, self.n_input_mirrors_))))   # encoded frames per product
        for i in range(0, n * T, batch):
            e = self._encode_frames(frames[i:i + batch], 'input')
            e = e.reshape(len(e), -1).astype(dtype, copy=False)
            for M, out in zip(matrices, outs):
                out[i:i + batch] = e @ M.T
        return [out.reshape(n, T, -1) for out in outs]

    def _encode_frames(self, img, kind, for_dmd=False):
        """
        Mirror patterns of images (b, rows, cols): kind 'input' (clipped to [0, 1]) or 'state' (min-max scaled per
        image, or thresholded at its median for 'binary_threshold'). Returns (b, rows * cr, cols * cc), with
        (cr, cc) the encoding's cell: bool for the binary encodings, values for None and 'PWM' (uint8 grey levels
        if for_dmd).
        """
        enc = self.encoding_
        if kind == 'input':
            if not for_dmd and tuple(img.shape[-2:]) != tuple(self.enc_frame_shape_):
                img = resample(img, self.enc_frame_shape_)
            if enc is None:
                return img
            threshold = self.threshold
            v = img if enc == 'binary_threshold' else np.clip(img, 0.0, 1.0)
        else:
            if enc is None:
                return img
            threshold = 'median'
            v = img if enc == 'binary_threshold' else _minmax(img)
        if enc == 'binary_threshold':
            return encode_binary_threshold(v, threshold)
        if enc == 'macro_pixel':
            return encode_macro_pixel(v, int(self.macro_pixel_size), self._macro_rank(v.shape[-2:]))
        if enc == 'byte2bit':
            return encode_byte2bit(v)
        grey = np.rint(np.clip(v, 0.0, 1.0) * 255)                    # 'PWM'
        return grey.astype(np.uint8) if for_dmd else (grey / 255).astype(np.float32)

    def _macro_rank(self, shape):
        n = int(self.macro_pixel_size)
        if str(self.macro_pixel_fill).lower() == 'bayer':
            return bayer_matrix(n)
        if getattr(self, '_rank_seed', None) is None:
            self._rank_seed = int(self.random_state.randint(2 ** 31 - 1))
        key = (int(shape[0]), int(shape[1]))
        cache = self.__dict__.setdefault('_rank_cache', {})
        if key not in cache:
            cache[key] = random_macro_rank(key[0], key[1], n, np.random.default_rng([self._rank_seed, *key]))
        return cache[key]

    def _encode_state(self, x, dtype):
        """States (n, n_res) -> encoded states (n, n_state_mirrors), for the simulations."""
        if self.encoding_ is None:
            return x
        e = self._encode_frames(np.asarray(x, dtype=np.float32).reshape(len(x), *self.res_shape_), 'state')
        return e.reshape(len(x), -1).astype(dtype, copy=False)

    def _twin_camera(self, intensity):
        """Camera frames of the digital twin: every frame scaled to its maximum and quantised to the camera bit depth."""
        frame = intensity / np.maximum(intensity.max(axis=1, keepdims=True), 1e-30)
        levels = 2 ** _pixel_bits(self.cam_bitdepth) - 1
        return np.rint(frame * levels) / levels

    def _camera_state(self, frame):
        """Camera frame -> state (n_res,): normalised (cam_normalize) and resized to the state grid."""
        f = np.asarray(frame, dtype=np.float32)
        if self.cam_normalize == 'max':
            f = f / max(float(f.max()), 1e-12)
        elif self.cam_normalize == 'full_scale':
            f = f / (2 ** _pixel_bits(self.cam_bitdepth) - 1)
        elif self.cam_normalize is not None:
            raise ValueError("cam_normalize must be 'max', 'full_scale' or None.")
        if f.shape != tuple(self.res_shape_):
            f = resample(f, self.res_shape_)
        return f.ravel()

    def _compose_pattern(self, frame, state):
        """
        The DMD pattern of one step: the input frame and the reservoir state, each resampled to fill its half of
        the DMD (in pixels of the encoding's cell) and encoded. True = light to the fibre (before dmd_invert).
        """
        H, W = self.dmd_shape_
        if str(self.dmd_layout).lower().replace('_', '-') == 'top-bottom':
            regions = ((0, H // 2, 0, W), (H // 2, H, 0, W))
        else:
            regions = ((0, H, 0, W // 2), (0, H, W // 2, W))
        pwm = self.encoding_ == 'PWM'
        canvas = np.zeros((H, W), dtype=np.uint8 if pwm else bool)
        ch, cw = self.cell_
        images = ((np.asarray(frame, dtype=np.float32), 'input'),
                  (np.asarray(state, dtype=np.float32).reshape(self.res_shape_), 'state'))
        for (img, kind), (r0, r1, c0, c1) in zip(images, regions):
            grid = ((r1 - r0) // ch, (c1 - c0) // cw)
            patt = self._encode_frames(resample(img, grid)[None], kind, for_dmd=True)[0]
            oy, ox = ((r1 - r0) - patt.shape[0]) // 2, ((c1 - c0) - patt.shape[1]) // 2
            canvas[r0 + oy:r0 + oy + patt.shape[0], c0 + ox:c0 + ox + patt.shape[1]] = patt
        return canvas

    def _dmd_bytes(self, pattern):
        """Pattern -> bytes for AlpSeqPut: packed 8 mirrors per byte, top row first (binary), or 1 byte per mirror (PWM)."""
        if self.encoding_ == 'PWM':
            grey = 255 - pattern if self.dmd_invert else pattern
            return np.ascontiguousarray(grey, dtype=np.uint8).ravel()
        mirrors = ~pattern if self.dmd_invert else pattern
        return np.packbits(mirrors, axis=1).ravel()

    def dmd_pattern(self, frame, state=None, as_uploaded=False):
        """
        The DMD pattern of one reservoir step, for checking an encoding before (or without) the hardware.

        frame : one input frame, (rows, cols) or (rows * cols,), values in [0, 1]
        state : reservoir state (n_res,); None uses a random state, as after a reset
        as_uploaded : False returns the (H, W) mirror pattern, True = light to the fibre; True returns the
            bytes sent to the DMD (inverted if dmd_invert, packed 8 mirrors per byte for binary encodings)
        """
        frame = np.asarray(frame, dtype=np.float32)
        if not hasattr(self, 'frame_shape_'):
            self._configure(frame.reshape(1, 1, *frame.shape) if frame.ndim == 2 else frame.reshape(1, 1, -1))
        if self.encoding_ is None:
            raise ValueError("The DMD only shows binary patterns: set encoding_method.")
        frame = frame.reshape(self.frame_shape_)
        if state is None:
            state = np.random.default_rng(0).uniform(size=self.n_res)
        pattern = self._compose_pattern(frame, np.asarray(state, dtype=np.float32).ravel())
        return self._dmd_bytes(pattern) if as_uploaded else pattern

    # ---------------------------------------------------------------------------------------- hardware
    def open_hardware(self):
        """
        Opens the DMD and the camera (testing_mode='optical'). fit and predict_and_score open and close them
        on their own; open them yourself to keep them open across calls, e.g. `with Reservoir(...) as b: ...`.
        """
        if self._optics is not None:
            return self
        if _canonical(self.testing_mode, _TESTING_MODES, 'testing_mode') != 'optical':
            raise ValueError("open_hardware() needs testing_mode='optical'.")
        encoding = canonical_encoding(self.encoding_method)
        if encoding is None:
            raise ValueError("The DMD only shows binary patterns: set encoding_method.")
        optics = OpticalSetup(width_dmd=self.width_dmd, height_dmd=self.height_dmd, framerate=self.framerate,
                              bitdepth=8 if encoding == 'PWM' else 1, width_cam=self.width_cam,
                              height_cam=self.height_cam, cam_offset=self.cam_offset, cam_bitdepth=self.cam_bitdepth,
                              cam_exposure=self.cam_exposure, cam_gain=self.cam_gain, trigger=self.cam_trigger,
                              alp_version=self.alp_version, alp_lib_dir=self.alp_lib_dir, verbose=bool(self.verbose))
        if optics.trigger == 'hardware' and optics.cam_exposure > optics.picture_time_us:
            warnings.warn(f"cam_exposure ({optics.cam_exposure:g} us) is longer than the DMD picture time "
                          f"({optics.picture_time_us} us at framerate {self.framerate}): the camera integrates "
                          "beyond the picture.")
        self._optics = optics.open()
        self.dmd_shape_ = self._optics.dmd_shape
        return self

    def close_hardware(self):
        """Releases the DMD and the camera (safe to call more than once)."""
        optics, self._optics = self._optics, None
        if optics is not None:
            optics.close()
        return self

    def __enter__(self):
        if _canonical(self.testing_mode, _TESTING_MODES, 'testing_mode') == 'optical':
            self.open_hardware()
        return self

    def __exit__(self, *exc):
        self.close_hardware()
        return False

    @contextmanager
    def _hardware(self):
        """Opens the optical setup for one fit / predict (unless it is open) and releases it afterwards, also after
        an error or a keyboard interrupt."""
        if self.testing_mode_ != 'optical' or self._optics is not None:
            yield
            return
        self.open_hardware()
        try:
            yield
        finally:
            self.close_hardware()

    # ------------------------------------------------------------------------------------ fit / predict
    def fit(self, input_data, true_output=None):
        """
        Iterates the reservoir with the training input and fits the readout.

        supervised   : input_data (n_sequences, T, rows, cols) or (n_sequences, T, rows * cols); true_output labels
        unsupervised : input_data as above; clusters the final states
        forecast     : input_data (n_sequences, T, D), a movie; the readout learns the next frame (true_output is
                       not used)
        """
        mode = _canonical(self.mode, _MODES, 'mode')
        if mode == 'forecast':
            return self._fit_forecast(input_data)
        if mode == 'supervised' and true_output is None:
            raise ValueError("Labels are required for supervised mode.")
        self._configure(input_data)
        start = time.time()
        if self.verbose:
            print('Reservoir Computing algorithm - Training phase:\n')
        self.initialize()
        init_end = time.time()
        self.init_timer = init_end - start
        if self.verbose:
            print('Initialization complete. \t\tElapsed time: ' + str(self.init_timer) + ' s')

        with self._hardware():
            states = self.iterate(input_data)                   # a new random state for every sequence
        iterate_end = time.time()
        self.iterate_timer = iterate_end - init_end
        if self.verbose:
            print('Reservoir iterations complete. \t\tElapsed time: ' + str(self.iterate_timer) + ' s')

        features = self._readout_features(states)
        if self.mode_ == 'supervised':
            self.output_w = self.train_supervised(features, true_output)
            self.fit_score = accuracy_score(true_output, self.clf.predict(features))
        else:
            self.train_unsupervised(features)
            self.res_states = self._preprocess(features, is_fitting=True)
            self.fit_score = silhouette_score(self.res_states, self.labels_cluster)

        if self.verbose:
            self.train_timer = time.time() - iterate_end
            print('Training complete. \t\t\tElapsed time: ' + str(self.train_timer) + ' s')
            print('Training score: ' + str(self.fit_score))
        self._save_weights()
        return self

    def predict_and_score(self, input_data, true_output=None, detailed_score=False):
        """
        supervised   : returns (predicted labels, accuracy), or (labels, accuracy, confusion matrix) with
                       detailed_score; the accuracy is None without true_output
        unsupervised : returns the accuracy of the training clusters against true_output (Hungarian matching),
                       or their silhouette score without true_output
        forecast     : input_data (1, T, D), the test movie. Returns (pred_output, score), or
                       (pred_output, rmse, rmse_vec, rmse_vert) with detailed_score, as reservoir_estimator_2D_pred_v2
        """
        check_is_fitted(self, 'frame_shape_')
        if self.mode_ == 'forecast':
            return self._predict_forecast(input_data, detailed_score=detailed_score)
        start = time.time()
        if self.mode_ == 'supervised':
            if self.verbose:
                print('Reservoir Computing algorithm - Testing phase:\n')
            with self._hardware():
                states = self.iterate(input_data)
            iterate_end = time.time()
            if self.verbose:
                print('Reservoir iterations complete. \t\tElapsed time: ' + str(iterate_end - start) + ' s')
            self.res_states = self._readout_features(states)
            pred_output = self.clf.predict(self.res_states)
            self.y_score = self.clf.decision_function(self.res_states)
            if true_output is None:
                acc, cm = None, None
            else:
                acc, cm = self.detailed_pred_score(pred_output, true_output)
        else:
            check_is_fitted(self, 'clf')
            predictions = self.labels_cluster
            if true_output is not None:
                # align the arbitrary cluster ids with the labels (Hungarian algorithm), then score
                cm = confusion_matrix(true_output, predictions)
                row_indices, col_indices = linear_sum_assignment(-cm)
                label_mapping = {cluster_id: true_label for true_label, cluster_id in zip(row_indices, col_indices)}
                aligned_predictions = np.array([label_mapping.get(val, -1) for val in predictions])
                acc = accuracy_score(true_output, aligned_predictions)
            else:
                X_flattened = np.reshape(self.res_states, (self.res_states.shape[0], -1))
                acc = silhouette_score(X_flattened, predictions) if len(np.unique(predictions)) > 1 else 0.0
        if self.verbose:
            print('Testing complete. \t\t\tElapsed time: ' + str(time.time() - start) + ' s')
            print('Testing score: ' + str(acc) + '\n')
        if self.mode_ == 'unsupervised':
            return acc
        return (pred_output, acc, cm) if detailed_score else (pred_output, acc)

    def predict(self, input_data):
        """Class labels (supervised), cluster labels (unsupervised) or the forecast frames pred_output (forecast)."""
        check_is_fitted(self, 'frame_shape_')
        if self.mode_ == 'forecast':
            return self._predict_forecast(input_data)[0]
        with self._hardware():
            features = self._readout_features(self.iterate(input_data))
        if self.mode_ == 'supervised':
            return self.clf.predict(features)
        return self.clf.predict(self._preprocess(features, metric='cosine'))

    def _readout_features(self, states):
        """The last n_roi states of every sequence, flattened: (n_sequences, n_roi * n_res)."""
        features = states[:, states.shape[1] - self.n_roi:, :].reshape(states.shape[0], -1)
        if not np.isfinite(features).all():
            raise ValueError("The reservoir states contain NaN or Inf: the reservoir diverged (lower input_scale / "
                             "res_scale, or use an encoding).")
        return features

    def _save_weights(self):
        if self.save:
            os.makedirs('out', exist_ok=True)
            with open('out/weights.out', 'w') as f:
                print(self.output_w, file=f)
            if self.verbose:
                print('Results saved in memory.')

    # ------------------------------------------------------------------------------------- forecasting
    def _fit_forecast(self, input_data):
        """Trains the readout to map the state after frame t to frame t + 1 (reservoir_estimator_2D_pred_v2.fit)."""
        input_data = data_preprocessing(input_data, standardize=self.input_standardize,
                                        scale_min_max=self.scale_input_MinMax)
        self._configure(input_data)
        start = time.time()
        if self.verbose:
            print('Reservoir Computing algorithm - Training phase:\n')
        self.initialize()
        x0 = self.reset_state(input_data.shape[0])
        true_output = roll_and_concat(input_data, roll_num=1)  # the next frame of every frame
        init_end = time.time()
        self.init_timer = init_end - start
        if self.verbose:
            print('Initialization complete. \t\tElapsed time: ' + str(self.init_timer) + ' s')

        with self._hardware():
            states = self.iterate(input_data, initial_state=x0)
        iterate_end = time.time()
        self.iterate_timer = iterate_end - init_end
        if self.verbose:
            print('Reservoir iterations complete. \t\tElapsed time: ' + str(self.iterate_timer) + ' s')
        states = states[:, self.forget:, :].reshape(-1, self.n_res)          # drop the transient states
        true_output = true_output[:, self.forget:, :].reshape(-1, true_output.shape[-1])
        if not np.isfinite(states).all():
            raise ValueError("The reservoir states contain NaN or Inf: the reservoir diverged.")
        self.output_w = self.train_regression(states, true_output)
        if self.verbose:
            print(f"The shape of the output_w is: {self.output_w.shape}")
        self.fit_score = self.score_metric(self.output(states), true_output)
        if self.verbose:
            self.train_timer = time.time() - iterate_end
            print('Training complete. \t\t\tElapsed time: ' + str(self.train_timer) + ' s')
            print('Training score: ' + str(self.fit_score))
        self._save_weights()
        return self

    def _predict_forecast(self, input_data, detailed_score=False):
        """
        Recursive forecast of rec_pred_steps frames in parallel_test_runs runs (reservoir_estimator_2D_pred_v2).
        The reservoir runs over the recorded test frames 0 ... forget + runs - 1; run r branches off after frame
        forget + r and then feeds every forecast frame back as the next input. pred_output[r, k*D:(k+1)*D] is the
        forecast of test frame forget + r + 1 + k.
        """
        data = np.asarray(input_data)
        n_sequence, sequence_length = data.shape[:2]
        if n_sequence != 1:
            raise ValueError("Forecasting runs on one test movie: input_data must have shape (1, T, D).")
        total_pred_steps, n_runs = int(self.rec_pred_steps), int(self.parallel_test_runs)
        self.forget = sequence_length - total_pred_steps - n_runs
        if self.forget < 0:
            raise ValueError(f"The test movie has {sequence_length} frames, fewer than rec_pred_steps + "
                             f"parallel_test_runs = {total_pred_steps + n_runs}.")
        data = data_preprocessing(data, standardize=self.input_standardize, scale_min_max=self.scale_input_MinMax)
        movie = data.reshape(n_sequence, sequence_length, -1)
        spatial_points = movie.shape[-1]
        # recorded frames forecast by run r: forget + r + 1 ... forget + r + total_pred_steps
        true_output = np.stack([movie[0, self.forget + r + 1:self.forget + r + 1 + total_pred_steps].reshape(-1)
                                for r in range(n_runs)])

        start = time.time()
        if self.verbose:
            print('Reservoir Computing algorithm - Testing phase:\n')
        x0 = self.reset_state(1)
        init_end = time.time()
        if self.verbose:
            print('Initialization complete. \t\tElapsed time: ' + str(init_end - start) + ' s')

        pred_output = np.zeros((n_runs, spatial_points * total_pred_steps))
        with self._hardware():
            warm_up = self.iterate(movie[:, :sequence_length - total_pred_steps], initial_state=x0)
            states = warm_up[0, self.forget:]                   # (n_runs, n_res): run r starts after frame forget + r
            for i in self._steps(total_pred_steps, desc='reservoir update'):
                if i:
                    states = self.iterate(frames, initial_state=states)   # one closed-loop step of every run
                frames = self.output(states)
                pred_output[:, i * spatial_points:(i + 1) * spatial_points] = frames
        iterate_end = time.time()
        if self.verbose:
            print('Reservoir iterations complete. \t\tElapsed time: ' + str(iterate_end - init_end) + ' s')

        rmse, rmse_vec, rmse_vert = self.detailed_pred_score(pred_output, true_output, spatial_points,
                                                             max_abs=np.abs(movie[0, self.forget:]).max())
        score = 1 - np.mean(rmse)
        if self.verbose:
            print('Testing complete. \t\t\tElapsed time: ' + str(time.time() - iterate_end) + ' s')
            print('Testing score: ' + str(score))
        if detailed_score:
            return pred_output, rmse, rmse_vec, rmse_vert
        return pred_output, score

    # ----------------------------------------------------------------------------------------- readouts
    def train_supervised(self, features, y):
        """Linear classifier on the readout features (n_sequences, n_roi * n_res)."""
        method = str(self.train_method).lower()
        if method == 'ridge':
            clf = sklearn.linear_model.RidgeClassifier(alpha=self.train_alpha, fit_intercept=True, copy_X=True,
                                                       max_iter=None, tol=0.0001, class_weight=None, solver='auto',
                                                       positive=False, random_state=None)
        elif method == 'sgd':
            clf = sklearn.linear_model.SGDClassifier(alpha=self.train_alpha)
        elif method in ('lr', 'logistic', 'logisticregression'):
            clf = sklearn.linear_model.LogisticRegression(C=self.train_alpha, max_iter=10000)
        elif method == 'perceptron':
            clf = sklearn.linear_model.Perceptron(penalty='l2', alpha=self.train_alpha)
        else:
            raise ValueError("train_method for classification must be 'Ridge', 'SGD', 'LR' or 'Perceptron'.")
        clf.fit(features, y)
        self.clf = clf
        return clf

    def train_unsupervised(self, features):
        """Clusters the readout features (cosine-normalised)."""
        X = self._preprocess(features, is_fitting=True, metric='cosine')
        method = str(self.train_method).lower()
        if method == 'kmeans':
            clf = KMeans(n_clusters=self.n_clusters, init='k-means++', n_init='auto', max_iter=1000, tol=0.0001,
                         verbose=0, random_state=self.random_state, copy_x=True, algorithm='lloyd')
            clf.fit(X)
            self.labels_cluster = clf.labels_
        elif method == 'gmm':
            clf = GaussianMixture(n_components=self.n_clusters, random_state=self.random_state)
            self.labels_cluster = clf.fit_predict(X)
        else:
            raise ValueError("train_method for clustering must be 'KMeans' or 'GMM'.")
        self.clf = clf
        return clf

    def train_regression(self, concat_states, y):
        """Linear regression from the states (n_samples, n_res) to the next frames (n_samples, D)."""
        concat_states = concat_states.reshape(-1, concat_states.shape[-1])
        y = y.reshape(-1, y.shape[-1])
        method = str(self.train_method).lower()
        if method == 'explicit':
            output_w, res, rnk, s = lstsq(concat_states, y)
            return output_w
        if method == 'explicit_sklearn':
            clf = sklearn.linear_model.LinearRegression(fit_intercept=False)
            clf.fit(np.real_if_close(concat_states, tol=1e5), y)
            return clf.coef_.T
        if method == 'ridge':
            clf = sklearn.linear_model.Ridge(fit_intercept=False, alpha=self.train_alpha)
            clf.fit(concat_states, y)
            return clf.coef_.T
        if method == 'sgd':
            clf = sklearn.linear_model.SGDRegressor(fit_intercept=False, max_iter=50000, tol=1e-5,
                                                    alpha=self.train_alpha)
            clf.fit(np.real_if_close(concat_states, tol=1e5), y)
            return clf.coef_.T
        if method == 'ridge_parallel':
            from sklearn.multioutput import MultiOutputRegressor
            clf = MultiOutputRegressor(sklearn.linear_model.Ridge(fit_intercept=False, alpha=self.train_alpha),
                                       n_jobs=3)
            clf.fit(concat_states, y)
            return np.array([est.coef_ for est in clf.estimators_]).T
        raise ValueError("train_method for forecasting must be 'ridge', 'explicit', 'explicit_sklearn', 'sgd' "
                         "or 'ridge_parallel'.")

    def output(self, concat_states):
        """Forecast readout: states (n, n_res) -> frames (n, D)."""
        return np.dot(concat_states, self.output_w)

    @staticmethod
    def score_metric(pred_output, output):
        return 1 - np.sum(np.abs(pred_output - output) ** 2) / max(np.sum(np.abs(output - np.mean(output)) ** 2),
                                                                   np.sum(np.abs(pred_output - np.mean(pred_output)) ** 2))

    def detailed_pred_score(self, pred_output, true_data, spatial_points=None, max_abs=None):
        """
        Classification: (accuracy, confusion matrix), printed.
        Forecast: (rmse, rmse_vec, rmse_vert) as reservoir_estimator_2D_pred_v2. rmse[r, n - 1] is the RMSE of
        the first n forecast frames of run r, divided by the mean RMSE of a random forecast (uniform in
        [0, max |recorded|]); rmse_vec and rmse_vert are its means over the runs and over the frames.
        """
        if getattr(self, 'mode_', None) != 'forecast':
            acc = accuracy_score(true_data, pred_output)
            print("Test accuracy:", acc)
            cm = confusion_matrix(true_data, pred_output)
            print("Confusion Matrix:\n", cm)
            return acc, cm
        total_pred = int(self.rec_pred_steps)
        n_runs = pred_output.shape[0]
        true_data = np.asarray(true_data)[:n_runs]
        if max_abs is None:
            max_abs = np.abs(true_data).max()
        counts = np.arange(1, total_pred) * spatial_points

        def cumulative_rmse(prediction):
            err = ((prediction - true_data) ** 2).reshape(n_runs, total_pred, spatial_points).sum(-1)
            return np.sqrt(np.cumsum(err, axis=1)[:, :total_pred - 1] / counts)

        rmse = cumulative_rmse(pred_output)
        rmse_rand = cumulative_rmse(self.random_state.rand(*pred_output.shape) * max_abs)
        rmse = rmse / np.mean(rmse_rand)
        return rmse, np.mean(rmse, axis=0), np.mean(rmse, axis=1)

    def activation(self):
        """ Activation function for reservoir iterations """
        if self.activation_fun == 'tanh':
            return lambda x: np.tanh(x)
        elif self.activation_fun == 'complex tanh':
            return lambda x: np.tanh(np.abs(x)**2)
        elif self.activation_fun == 'phase':
            return lambda x: np.exp(1j * x / np.amax(np.abs(x)) * self.activation_param)
        elif self.activation_fun == 'abs phase':
            return lambda x: np.exp(1j * np.abs(x) / np.amax(np.abs(x)) * self.activation_param)
        elif self.activation_fun == 'fixed phase':
            return lambda x: np.exp(1j * x * self.activation_param)
        elif self.activation_fun == 'phase 8bit':
            def fun(x):
                x = np.array(np.abs(x) / np.amax(np.abs(x)) * 255, dtype='int') / 255
                return np.exp(1j * x * self.activation_param)
            return fun
        elif self.activation_fun == 'binary threshold':
            return lambda x: np.abs(x) > np.median(np.abs(x))  # to activate the half of the neurons
        elif self.activation_fun == 'abs':
            return lambda x: np.abs(x)
        elif self.activation_fun == 'intensity':
            def fun(x):
                x = np.abs(x) ** 2
                if self.activation_param is None:
                    self.activation_param = np.amin(x) + (np.amax(x) - np.amin(x))*1.45
                self.yy = x
                return x * (x < self.activation_param) + self.activation_param * (x >= self.activation_param)
            return fun
        elif self.activation_fun == 'amplitude_ceiling':
            def fun(x):
                amplitude = np.abs(x)
                phase = np.imag(x)
                self.yy = amplitude
                return amplitude * np.exp(1j*phase) * (
                        amplitude < self.activation_param) + self.activation_param * np.exp(1j*phase) * (amplitude >= self.activation_param)
            return fun
        elif self.activation_fun == 'intensity_in_tanh':
            def fun(x):
                x = np.abs(x)
                if (self.activation_param is None) or (self.activation_param1 is None):
                    self.activation_param = np.amin(x) + (np.amax(x) - np.amin(x)) * 1.7
                    x = self.activation_param - (
                            x * (x < self.activation_param) + self.activation_param * (x >= self.activation_param))
                    self.activation_param1 = np.amin(x) * 0.9
                else:
                    x = self.activation_param - (
                            x * (x < self.activation_param) + self.activation_param * (x >= self.activation_param))
                if self.activation_param2 is None:
                    self.activation_param2 = 4
                x = 1 - np.tanh(self.activation_param2*(x-self.activation_param1)/(self.activation_param-self.activation_param1))
                self.yy = x
                return x
            return fun
        elif self.activation_fun is None:
            def fun(x):
                return x
            return fun
        else:  # in this last case, we allow external definition of the activation function
            return self.activation_fun

    def _preprocess(self, X, is_fitting=False, metric='euclidean', use_pca=False):
        """Internal helper to apply PCA and Normalization consistently."""
        # 1. Flatten the images
        X_processed = np.reshape(X, (X.shape[0], -1))
        
        # 2. Apply L2 Normalization if Cosine Similarity is requested
        if metric == 'cosine':
            X_processed = normalize(X_processed, norm='l2', axis=0)
        elif metric != 'euclidean':
            raise ValueError("Metric must be 'euclidean' or 'cosine'.")

        # 3. Apply PCA Dimensionality Reduction
        if use_pca:
            if is_fitting:
                self.pca_ = PCA(n_components=10, random_state=self.random_state)
                X_processed = self.pca_.fit_transform(X_processed)
            else:
                check_is_fitted(self, ['pca_'])
                X_processed = self.pca_.transform(X_processed)
                
        return X_processed

    # ----------------------------------------------------------------------------------------- figures

    def plot_confusion_matrix_percent(self, pred_output, true_data, class_names=None, cmap='viridis', saveSVG=False, save_path=None):
        """ Plot confusion matrix in percentage format """
        # Set the default font to Arial
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Arial"]
        cm = confusion_matrix(true_data, pred_output)
        # cm_percent = cm / cm.sum(axis=1, keepdims=True) * 100

        fig, ax = plt.subplots(figsize=(6, 5))
        
        # Pass the cmap parameter to imshow
        im = ax.imshow(cm, cmap=cmap)

        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")

        if class_names is not None:
            ax.set_xticks(np.arange(len(class_names)))
            ax.set_yticks(np.arange(len(class_names)))
            ax.set_xticklabels(class_names)
            ax.set_yticklabels(class_names)

        # Annotate each cell
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                # Optional: dynamic text color for better readability
                text_color = "white" if cm[i, j] > (cm.max() / 2) else "black"
                ax.text(
                    j, i,
                    f"{cm[i, j]:.1f}",
                    ha="center", va="center", color=text_color
                )

        # fig.colorbar(im, ax=ax, fraction=0.046)
        plt.title("Confusion Matrix")
        plt.tight_layout()
        if saveSVG:
            plt.savefig(os.path.join(save_path))
        plt.show()

    def plot_multiclass_roc(self, true_data, class_names=None, line_color='viridis', saveSVG=False, save_path=None):
        # LabelBinarizer safely handles any class labels (e.g., 1 and 2, or 'A' and 'B')
        lb = LabelBinarizer()
        y_true_bin = lb.fit_transform(true_data)
        
        # If binary classification, LabelBinarizer returns a single column.
        # We need two columns (Class 0 and Class 1) to plot both curves easily.
        if y_true_bin.shape[1] == 1:
            y_true_bin = np.hstack((1 - y_true_bin, y_true_bin))
            
        n_classes = y_true_bin.shape[1]

        # 2. Format y_score to match the number of classes
        # If y_score is 1D (typical for some binary classifiers), convert to 2D
        if len(self.y_score.shape) == 1 or self.y_score.shape[1] == 1:
            y_score_2d = np.zeros((len(self.y_score), 2))
            y_score_2d[:, 1] = self.y_score.ravel()
            y_score_2d[:, 0] = 1 - self.y_score.ravel()
        else:
            y_score_2d = self.y_score

        # 3. Plotting
        # Set the default font to Arial
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Arial"]
        plt.figure(figsize=(7, 6))

        for i in range(n_classes):
            # Now y_true_bin is guaranteed to only contain 0.0 and 1.0
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_score_2d[:, i])
            roc_auc = auc(fpr, tpr)
            
            label = (
                f"{class_names[i]} (AUC = {roc_auc:.3f})"
                if class_names is not None and i < len(class_names)
                else f"Class {i} (AUC = {roc_auc:.3f})"
            )

            plt.plot(fpr, tpr, linewidth=2, label=label)

        # Plot the random guess baseline
        plt.plot([0, 1], [0, 1], linestyle="--", color=line_color, label="Random Guess")
        
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve (One-vs-Rest)")
        plt.legend(loc="lower right")
        plt.grid(True)
        plt.tight_layout()
        if saveSVG:
            plt.savefig(os.path.join(save_path))
        plt.show()

    def plot_clustering_Silhouette(self, cmap='viridis', saveSVG=False, save_path=None):
        """ Plot clustering results in PCA and Silhouette format """
        check_is_fitted(self, 'clf')

        # Set the default font to Arial
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Arial"]
        predictions = self.labels_cluster

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # 1. PCA Scatter Plot
        pca = PCA(n_components=2, random_state=self.random_state)
        X_2d = pca.fit_transform(self.res_states)
        
        scatter = ax1.scatter(X_2d[:, 0], X_2d[:, 1], c=predictions, cmap=cmap, 
                                edgecolor='k', s=50, alpha=0.7)
        # 1. Dynamically grab the correct centers based on the active algorithm
        if hasattr(self.clf, 'cluster_centers_'):
            raw_centers = self.clf.cluster_centers_
        elif hasattr(self.clf, 'means_'):
            raw_centers = self.clf.means_
        else:
            raw_centers = None

        # 2. Transform and plot the centers (if the algorithm supports them)
        if raw_centers is not None:
            centers_2d = pca.transform(raw_centers)
            ax1.scatter(centers_2d[:, 0], centers_2d[:, 1], c='red', marker='X', 
                        s=200, linewidths=3, label='Cluster Centers')
        
        ax1.set_title("PCA Projection of Image Clusters")
        ax1.set_xlabel("Principal Component 1")
        ax1.set_ylabel("Principal Component 2")
        ax1.legend()
        fig.colorbar(scatter, ax=ax1, label="Assigned Cluster")

        # 2. Silhouette Plot
        if len(np.unique(predictions)) > 1:
            silhouette_vals = silhouette_samples(self.res_states, predictions)
            y_lower = 10
            
            for i in range(self.n_clusters):
                # Aggregate the silhouette scores for samples belonging to cluster i, and sort them
                ith_cluster_silhouette_values = silhouette_vals[predictions == i]
                ith_cluster_silhouette_values.sort()

                size_cluster_i = ith_cluster_silhouette_values.shape[0]
                y_upper = y_lower + size_cluster_i

                color = plt.cm.viridis(float(i) / self.n_clusters)
                ax2.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_cluster_silhouette_values,
                                    facecolor=color, edgecolor=color, alpha=0.7)

                # Label the silhouette plots with their cluster numbers at the middle
                ax2.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
                y_lower = y_upper + 10  # 10 for the blank space between plots

            avg_score = silhouette_score(self.res_states, predictions)
            ax2.axvline(x=avg_score, color="green", linestyle="--", 
                        label=f"Average Score: {avg_score:.2f}")
            
            ax2.set_title("Silhouette Plot for Clusters")
            ax2.set_xlabel("Silhouette Coefficient Values")
            ax2.set_ylabel("Cluster Label")
            ax2.legend()
        else:
            ax2.text(0.5, 0.5, "Silhouette requires >1 cluster.", ha='center', va='center')

        plt.tight_layout()
        if saveSVG:
            plt.savefig(os.path.join(save_path))
        plt.show()

    def plot_clustering_PCA(self, true_data=None, cmap='viridis', saveSVG=False, save_path=None):
        # 1. Setup the PCA projection
        predictions = self.labels_cluster
        pca = PCA(n_components=2, random_state=self.random_state)
        X_2d = pca.fit_transform(self.res_states)
        
        # ---------------------------------------------------------
        # Scenario A: We DO NOT have true labels (Standard Clustering)
        # ---------------------------------------------------------
        if true_data is None:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            # [Keep your previous PCA Scatter Plot on ax1 here]
            scatter = ax1.scatter(X_2d[:, 0], X_2d[:, 1], c=predictions, cmap=cmap, 
                                    edgecolor='k', s=50, alpha=0.7)
                                    
            # 1. Dynamically grab the correct centers based on the active algorithm
            if hasattr(self.clf, 'cluster_centers_'):
                raw_centers = self.clf.cluster_centers_
            elif hasattr(self.clf, 'means_'):
                raw_centers = self.clf.means_
            else:
                raw_centers = None

            # 2. Transform and plot the centers (if the algorithm supports them)
            if raw_centers is not None:
                centers_2d = pca.transform(raw_centers)
                ax1.scatter(centers_2d[:, 0], centers_2d[:, 1], c='red', marker='X', 
                            s=200, linewidths=3, label='Cluster Centers')
            
            ax1.set_title("PCA Projection of Image Clusters")
            fig.colorbar(scatter, ax=ax1, label="Assigned Cluster")
            
            # [Keep your previous Silhouette Plot on ax2 here]
            # ... 
            
            plt.tight_layout()
            plt.show()

        # ---------------------------------------------------------
        # Scenario B: We HAVE true labels (External Evaluation)
        # ---------------------------------------------------------
        else:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            # Plot 1: PCA with Shape (True Label) and Color (Cluster)
            unique_labels = np.unique(true_data)
            markers = ['o', 's', '^', 'D', 'v'] # Circle, Square, Triangle, etc.
            
            for idx, label in enumerate(unique_labels):
                # Filter data for the current true label
                mask = (true_data == label)
                ax1.scatter(X_2d[mask, 0], X_2d[mask, 1], 
                            c=predictions[mask], cmap=cmap,
                            marker=markers[idx % len(markers)], 
                            edgecolor='k', s=80, alpha=0.8,
                            label=f'True Label: {label}')

            # --- NEW: Add index labels to each data point ---
            # Loop through all points in the PCA-transformed dataset
            for i in range(len(X_2d)):
                ax1.annotate(str(i), 
                            (X_2d[i, 0], X_2d[i, 1]), # Coordinates of the point
                            textcoords="offset points", 
                            xytext=(0, 7),            # Offset by 7 points vertically
                            ha='center',              # Horizontally center the text
                            fontsize=8,               # Adjust size to prevent clutter
                            alpha=0.7)                # Slight transparency
            # ------------------------------------------------
                            
            centers_2d = pca.transform(self.clf.cluster_centers_)
            ax1.scatter(centers_2d[:, 0], centers_2d[:, 1], c='Gray', marker='X', 
                        s=200, linewidths=3, label='Cluster Centers')
            
            ax1.set_title("Clusters (Color) vs. True Labels (Shape)")
            ax1.set_xlabel("Principal Component 1")
            ax1.set_ylabel("Principal Component 2")
            ax1.legend()

            # Plot 2: Contingency Table (Cross-Tabulation)
            # This shows the overlap between arbitrary clusters and actual labels
            cm = confusion_matrix(true_data, predictions)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, 
                                            display_labels=unique_labels)
            disp.plot(ax=ax2, cmap=cmap, colorbar=False)
            
            ax2.set_title("Cluster vs. True Label Overlap")
            ax2.set_xlabel("Predicted Cluster ID")
            ax2.set_ylabel("True Ground Label")

            plt.tight_layout()
            if saveSVG:
                plt.savefig(os.path.join(save_path))
            plt.show()

    def plot_clustering_PCA_interactive(self, X_train_original=None, true_data=None, cmap='viridis', saveSVG=False, save_path=None):
        # 1. Setup the PCA projection
        predictions = self.labels_cluster
        pca = PCA(n_components=2, random_state=self.random_state)
        X_2d = pca.fit_transform(self.res_states)
        
        # ---------------------------------------------------------
        # Scenario A: We DO NOT have true labels (Standard Clustering)
        # ---------------------------------------------------------
        if true_data is None:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            # [Keep your previous PCA Scatter Plot on ax1 here]
            scatter = ax1.scatter(X_2d[:, 0], X_2d[:, 1], c=predictions, cmap=cmap, 
                                    edgecolor='k', s=50, alpha=0.7)
                                    
            # 1. Dynamically grab the correct centers based on the active algorithm
            if hasattr(self.clf, 'cluster_centers_'):
                raw_centers = self.clf.cluster_centers_
            elif hasattr(self.clf, 'means_'):
                raw_centers = self.clf.means_
            else:
                raw_centers = None

            # 2. Transform and plot the centers (if the algorithm supports them)
            if raw_centers is not None:
                centers_2d = pca.transform(raw_centers)
                ax1.scatter(centers_2d[:, 0], centers_2d[:, 1], c='red', marker='X', 
                            s=200, linewidths=3, label='Cluster Centers')
            
            ax1.set_title("PCA Projection of Image Clusters")
            fig.colorbar(scatter, ax=ax1, label="Assigned Cluster")
            
            # [Keep your previous Silhouette Plot on ax2 here]
            # ... 
            
            plt.tight_layout()
            plt.show()

        # ---------------------------------------------------------
        # Scenario B: We HAVE true labels (External Evaluation)
        # ---------------------------------------------------------
        else:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

            # Plot 1: PCA with Shape (True Label) and Color (Cluster)
            unique_labels = np.unique(true_data)
            markers = ['o', 's', '^', 'D', 'v'] # Circle, Square, Triangle, etc.

            # We need to store the scatter objects and their corresponding original indices
            scatters = []
            indices_list = [] 

            for idx, label in enumerate(unique_labels):
                # Filter data for the current true label
                mask = (true_data == label)
                
                # Get the original index positions where this mask is True
                original_indices = np.where(mask)[0]
                
                sc = ax1.scatter(X_2d[mask, 0], X_2d[mask, 1], 
                                c=predictions[mask], cmap=cmap,
                                marker=markers[idx % len(markers)], 
                                edgecolor='k', s=80, alpha=0.8,
                                label=f'True Label: {label}')
                
                scatters.append(sc)
                indices_list.append(original_indices)
                            
            centers_2d = pca.transform(self.clf.cluster_centers_)
            ax1.scatter(centers_2d[:, 0], centers_2d[:, 1], c='Gray', marker='X', 
                        s=200, linewidths=3, label='Cluster Centers')

            ax1.set_title("Clusters (Color) vs. True Labels (Shape)")
            ax1.set_xlabel("Principal Component 1")
            ax1.set_ylabel("Principal Component 2")
            ax1.legend()

            # --- INTERACTIVE HOVER SETUP ---

            # 1. Create an OffsetImage object to hold the image data.
            # Note on zoom: If your X_train_original images are large (e.g., 1024x768), 
            # a zoom of 1.0 will cover the whole screen. Adjust zoom down (e.g., 0.1 or 0.2) as needed.
            imagebox = OffsetImage(X_train_original[0], zoom=0.1, cmap='gray')
            imagebox.image.axes = ax1

            # 2. Create an AnnotationBbox to place the image near the cursor.
            # Initially, it is hidden (set_visible(False)).
            ab = AnnotationBbox(imagebox, (0, 0), 
                                xybox=(30, 30), # Offset the image 30 pixels from the cursor
                                xycoords='data', 
                                boxcoords="offset points", 
                                pad=0.5, 
                                arrowprops=dict(arrowstyle="->", connectionstyle="angle,angleA=0,angleB=90,rad=3"))
            ax1.add_artist(ab)
            ab.set_visible(False)

            # 3. Define the hover event function
            def hover(event):
                # Only trigger if the mouse is inside the first subplot
                if event.inaxes == ax1:
                    is_hovering_point = False
                    
                    # Check every scatter collection to see if the mouse is over a point
                    for sc, orig_indices in zip(scatters, indices_list):
                        cont, ind = sc.contains(event)
                        if cont:
                            # Get the index of the specific point being hovered
                            point_idx_in_scatter = ind["ind"][0]
                            
                            # Map it back to the original X_train_original index
                            original_idx = orig_indices[point_idx_in_scatter]
                            
                            # Update the image data
                            imagebox.set_data(X_train_original[original_idx])
                            
                            # Update the position of the box to the point's coordinates
                            pos = sc.get_offsets()[point_idx_in_scatter]
                            ab.xy = pos
                            ab.set_visible(True)
                            fig.canvas.draw_idle()
                            is_hovering_point = True
                            break # Stop searching once we found the point
                    
                    # If the mouse is not over any point, hide the image box
                    if not is_hovering_point and ab.get_visible():
                        ab.set_visible(False)
                        fig.canvas.draw_idle()

            # 4. Connect the hover event to the figure
            fig.canvas.mpl_connect("motion_notify_event", hover)

            plt.show()

            # Plot 2: Contingency Table (Cross-Tabulation)
            # This shows the overlap between arbitrary clusters and actual labels
            cm = confusion_matrix(true_data, predictions)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, 
                                            display_labels=unique_labels)
            disp.plot(ax=ax2, cmap=cmap, colorbar=False)
            
            ax2.set_title("Cluster vs. True Label Overlap")
            ax2.set_xlabel("Predicted Cluster ID")
            ax2.set_ylabel("True Ground Label")

            plt.tight_layout()
            if saveSVG:
                plt.savefig(os.path.join(save_path))
            plt.show()

    def save_interactive_plot_culstering_PCA(self, X_train_original=None, true_data=None, cmap='viridis', saveHtml=False, save_path=None):
        import base64
        from io import BytesIO
        from PIL import Image
        from bokeh.plotting import figure, output_file, save, show
        from bokeh.models import ColumnDataSource, HoverTool
        from bokeh.transform import factor_cmap, factor_mark
        from bokeh.palettes import Category10

        # --- 1. Helper function to convert numpy images to base64 strings ---
        def image_to_base64(img_array):
            """Converts a 2D numpy array to a base64 encoded PNG string."""
            # Ensure image is uint8 (0-255)
            img_uint8 = (img_array - img_array.min()) / (img_array.max() - img_array.min()) * 255
            img_uint8 = img_uint8.astype(np.uint8)
            
            img = Image.fromarray(img_uint8)
            buffered = BytesIO()
            img.save(buffered, format="PNG")
            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
            return f"data:image/png;base64,{img_str}"

        # --- 2. Prepare the Data ---
        # Convert all your X_train_original images into base64 strings so they can live inside the HTML
        print("Encoding images to base64... (this might take a moment if n is large)")
        base64_images = [image_to_base64(img) for img in X_train_original]
        predictions = self.labels_cluster
        pca = PCA(n_components=2, random_state=self.random_state)
        X_2d = pca.fit_transform(self.res_states)
        
        # Convert true_data to strings for Bokeh's categorical coloring
        true_labels_str = [str(label) for label in true_data]
        unique_labels_str = list(np.unique(true_labels_str))

        cluster_str = [str(c) for c in predictions]
        unique_clusters_str = list(np.unique(cluster_str))
        
        # Package everything into a Bokeh ColumnDataSource
        source = ColumnDataSource(data=dict(
            x=X_2d[:, 0],
            y=X_2d[:, 1],
            label=true_labels_str,
            cluster=cluster_str,
            image=base64_images # The embedded images
        ))

        # --- 3. Build the Plot ---
        # Define the HTML layout for the hover tooltip
        # The @image syntax pulls the base64 string from our ColumnDataSource
        hover_html = """
            <div>
                <div>
                    <img
                        src="@image" height="100" alt="@image" width="100"
                        style="float: left; margin: 0px 15px 15px 0px;"
                        border="2"
                    ></img>
                </div>
                <div>
                    <span style="font-size: 14px; font-weight: bold;">True Label:</span>
                    <span style="font-size: 14px;">@label</span>
                </div>
                <div>
                    <span style="font-size: 14px; font-weight: bold;">Cluster:</span>
                    <span style="font-size: 14px;">@cluster</span>
                </div>
            </div>
        """

        # Create the figure
        p = figure(width=800, height=600, 
                title="PCA Clusters: Hover to see Original Image",
                x_axis_label="Principal Component 1", 
                y_axis_label="Principal Component 2",
                tools="pan,wheel_zoom,box_zoom,reset")

        # Add the HoverTool
        hover = HoverTool(tooltips=hover_html)
        p.add_tools(hover)

        # --- NEW: Define the Color and Shape Mappers ---
        # Ensure we have enough palettes/markers for your data
        available_markers = ['circle', 'square', 'triangle', 'diamond', 'inverted_triangle', 'asterisk', 'cross', 'x']
        markers = available_markers[:len(unique_labels_str)]

        # Map colors to the 'cluster' column
        color_map = factor_cmap('cluster', palette=Category10[10], factors=unique_clusters_str)

        # Map shapes to the 'label' column
        shape_map = factor_mark('label', markers=markers, factors=unique_labels_str)

        # Use p.scatter to apply both maps simultaneously
        p.scatter('x', 'y', source=source, 
                color=color_map, 
                marker=shape_map, 
                size=10, 
                alpha=0.8,
                legend_group='label') # Groups the legend by True Label

        p.legend.title = 'True Labels (Shapes)'
        p.legend.location = "top_right"

        # --- 4. Save and Show ---
        # This saves the plot to a standalone HTML file in your current directory
        if saveHtml:
            output_file(os.path.join(save_path))
        save(p)
        # This will open the HTML file in a new browser tab immediately
        show(p)
