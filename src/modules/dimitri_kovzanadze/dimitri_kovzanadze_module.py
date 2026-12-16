"""
Dimitri Kovzanadze - image enhancement module for the SRH ImageViewer.

Operations
----------
1. CLAHE                - local contrast enhancement (Zuiderveld, 1994)
2. Dehaze               - haze removal with the dark channel prior (He et al., 2009)
3. Low-Light Boost      - brightens dark photos by dehazing the inverted image (Dong et al., 2011)
4. Bilateral Filter     - noise removal that keeps edges (Tomasi & Manduchi, 1998)
5. Otsu Threshold       - automatic object / background separation (Otsu, 1979)

All algorithms use NumPy only. imageio is used only to read the file.
Inside this module, images are float arrays with values from 0 to 1.
"""
import os

import imageio.v3 as iio
import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QLabel, QPushButton, QSpinBox,
    QStackedWidget, QVBoxLayout, QWidget,
)

from modules.i_image_module import IImageModule

# Bigger images are shrunk when loaded, so every operation stays fast.
MAX_SIDE = 1600


# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------
def to_float(image: np.ndarray) -> np.ndarray:
    """Converts any image type to float values between 0 and 1."""
    if image.dtype == bool:
        return image.astype(np.float64)
    if np.issubdtype(image.dtype, np.integer):
        return image.astype(np.float64) / np.iinfo(image.dtype).max
    image = np.nan_to_num(image.astype(np.float64))
    highest = image.max()
    return np.clip(image / highest if highest > 1 else image, 0, 1)


def from_float(image: np.ndarray, like: np.ndarray) -> np.ndarray:
    """Converts a 0-1 float image back to the data type of the image `like`."""
    image = np.clip(image, 0, 1)
    if like.dtype == bool:
        return image > 0.5
    if np.issubdtype(like.dtype, np.integer):
        return np.round(image * np.iinfo(like.dtype).max).astype(like.dtype)
    highest = np.nan_to_num(like).max()
    return (image * highest if highest > 1 else image).astype(like.dtype)


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Brightness of each pixel. Green counts most, because our eyes do the same."""
    return rgb @ np.array([0.299, 0.587, 0.114])


def box_mean(image: np.ndarray, radius: int) -> np.ndarray:
    """
    Mean of the (2r+1)x(2r+1) window around each pixel.

    Uses an integral image (running sums), so the speed does not depend on
    the window size.
    """
    size = 2 * radius + 1
    padded = np.pad(image, radius, mode="edge")
    integral = np.pad(padded.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    total = (integral[size:, size:] - integral[:-size, size:]
             - integral[size:, :-size] + integral[:-size, :-size])
    return total / size ** 2


def min_filter(image: np.ndarray, radius: int) -> np.ndarray:
    """Minimum of the (2r+1)x(2r+1) window, done first on columns, then on rows."""
    windows = np.lib.stride_tricks.sliding_window_view
    size = 2 * radius + 1
    padded = np.pad(image, radius, mode="edge")
    columns_done = windows(padded, size, axis=0).min(axis=-1)
    return windows(columns_done, size, axis=1).min(axis=-1)


def guided_filter(guide: np.ndarray, image: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """
    Smooths `image`, but keeps the edges that exist in `guide` (He et al., 2010).

    In each window the result is a straight line of the guide: a * guide + b.
    """
    mean_guide = box_mean(guide, radius)
    mean_image = box_mean(image, radius)
    covariance = box_mean(guide * image, radius) - mean_guide * mean_image
    variance = box_mean(guide * guide, radius) - mean_guide ** 2

    a = covariance / (variance + eps)
    b = mean_image - a * mean_guide
    return box_mean(a, radius) * guide + box_mean(b, radius)


# ----------------------------------------------------------------------------
# 1. CLAHE - Contrast Limited Adaptive Histogram Equalization
# ----------------------------------------------------------------------------
def clahe_channel(channel: np.ndarray, tiles: int, clip_limit: float) -> np.ndarray:
    """Applies CLAHE to one 2D channel with values from 0 to 1."""
    height, width = channel.shape
    tiles = min(tiles, height, width)
    levels = np.round(channel * 255).astype(np.int64)

    # Step 1: pad the image so it can be cut into tiles of equal size.
    tile_h, tile_w = -(-height // tiles), -(-width // tiles)  # round up
    padded = np.pad(levels, ((0, tile_h * tiles - height), (0, tile_w * tiles - width)),
                    mode="symmetric")

    # Step 2: make one mapping table (old grey level -> new grey level) per tile.
    tables = np.empty((tiles, tiles, 256))
    pixels = tile_h * tile_w
    limit = max(clip_limit * pixels / 256, 1)
    for row in range(tiles):
        for col in range(tiles):
            tile = padded[row * tile_h:(row + 1) * tile_h, col * tile_w:(col + 1) * tile_w]
            histogram = np.bincount(tile.ravel(), minlength=256).astype(np.float64)

            # Cut the high peaks and share the cut pixels between all 256 levels.
            # Without this, noise in flat areas would become very strong.
            excess = np.maximum(histogram - limit, 0).sum()
            histogram = np.minimum(histogram, limit) + excess / 256

            # The cumulative histogram is the mapping table.
            tables[row, col] = histogram.cumsum() / pixels

    # Step 3: mix the tables of the 4 nearest tile centres (bilinear interpolation).
    # Without this, the borders between the tiles would be visible.
    y = np.clip((np.arange(height) + 0.5) / tile_h - 0.5, 0, tiles - 1)
    x = np.clip((np.arange(width) + 0.5) / tile_w - 0.5, 0, tiles - 1)
    top, left = np.floor(y).astype(int), np.floor(x).astype(int)
    bottom, right = np.minimum(top + 1, tiles - 1), np.minimum(left + 1, tiles - 1)
    weight_y, weight_x = (y - top)[:, None], (x - left)[None, :]
    top, bottom = top[:, None], bottom[:, None]
    left, right = left[None, :], right[None, :]

    upper = (1 - weight_x) * tables[top, left, levels] + weight_x * tables[top, right, levels]
    lower = (1 - weight_x) * tables[bottom, left, levels] + weight_x * tables[bottom, right, levels]
    return (1 - weight_y) * upper + weight_y * lower


def clahe(rgb: np.ndarray, tiles: int = 8, clip_limit: float = 2.0) -> np.ndarray:
    """Applies CLAHE to the brightness only, so the colours do not shift."""
    old = luminance(rgb)
    new = clahe_channel(old, tiles, clip_limit)
    # Adding the same change to R, G and B keeps the colour differences.
    return np.clip(rgb + (new - old)[..., None], 0, 1)


# ----------------------------------------------------------------------------
# 2. Dehaze - dark channel prior
# ----------------------------------------------------------------------------
def estimate_airlight(rgb: np.ndarray, dark: np.ndarray) -> np.ndarray:
    """Haze colour: the mean colour of the 0.1 % most hazy pixels."""
    count = max(dark.size // 1000, 1)
    most_hazy = np.argpartition(dark.ravel(), -count)[-count:]
    return np.maximum(rgb.reshape(-1, 3)[most_hazy].mean(axis=0), 0.05)


def dehaze(rgb: np.ndarray, strength: float = 0.9, radius: int = 7,
           min_transmission: float = 0.15) -> np.ndarray:
    """
    Removes haze by solving the haze model  I = J * t + A * (1 - t)  for J.

    I = hazy photo, J = clean photo, A = haze colour,
    t = transmission (how much of the real scene still reaches the camera).
    """
    # Step 1: dark channel = darkest colour value in a small window.
    # In a clean photo it is almost 0. If it is bright, there is haze.
    dark = min_filter(rgb.min(axis=2), radius)

    # Step 2: estimate the haze colour A and the transmission t.
    airlight = estimate_airlight(rgb, dark)
    transmission = 1 - strength * min_filter((rgb / airlight).min(axis=2), radius)

    # Step 3: the window makes t blocky, so follow the real edges of the photo.
    transmission = guided_filter(luminance(rgb), transmission, radius * 4, 1e-3)
    transmission = np.clip(transmission, min_transmission, 1)[..., None]

    # Step 4: solve the haze model for the clean photo J.
    return np.clip((rgb - airlight) / transmission + airlight, 0, 1)


# ----------------------------------------------------------------------------
# 3. Low-light boost
# ----------------------------------------------------------------------------
def low_light_boost(rgb: np.ndarray, strength: float = 0.8) -> np.ndarray:
    """An inverted dark photo looks like a hazy photo: invert, dehaze, invert back."""
    return 1 - dehaze(1 - rgb, strength=strength)


# ----------------------------------------------------------------------------
# 4. Bilateral filter
# ----------------------------------------------------------------------------
def bilateral_filter(rgb: np.ndarray, sigma_space: float = 2.0, sigma_color: float = 0.2) -> np.ndarray:
    """
    Weighted mean of the neighbours. A neighbour counts more if it is
    close in position AND close in colour, so edges stay sharp.
    """
    radius = max(int(np.ceil(2 * sigma_space)), 1)
    height, width = rgb.shape[:2]
    image = rgb.astype(np.float32)
    padded = np.pad(image, ((radius, radius), (radius, radius), (0, 0)), mode="symmetric"
                    if min(height, width) >= radius else "edge")

    total = np.zeros_like(image)
    weights = np.zeros((height, width, 1), dtype=np.float32)
    # Loop over the neighbours, not over the pixels: much faster in NumPy.
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            neighbour = padded[radius + dy:radius + dy + height, radius + dx:radius + dx + width]
            color_distance = ((neighbour - image) ** 2).sum(axis=2, keepdims=True)
            weight = np.exp(-(dy * dy + dx * dx) / (2 * sigma_space ** 2)
                            - color_distance / (2 * sigma_color ** 2))
            total += weight * neighbour
            weights += weight
    return total / weights


# ----------------------------------------------------------------------------
# 5. Otsu threshold
# ----------------------------------------------------------------------------
def otsu_level(gray: np.ndarray) -> int:
    """Finds the grey level (0-255) that separates dark and bright pixels best."""
    levels = np.round(gray * 255).astype(np.int64)
    probability = np.bincount(levels.ravel(), minlength=256) / levels.size

    weight_dark = probability.cumsum()
    sum_dark = (probability * np.arange(256)).cumsum()
    weight_bright = 1 - weight_dark

    # Variance between the two groups, for all 256 thresholds at once.
    product = weight_dark * weight_bright
    valid = product > 1e-12
    variance = np.zeros(256)
    variance[valid] = (sum_dark[-1] * weight_dark[valid] - sum_dark[valid]) ** 2 / product[valid]
    # If several thresholds are equally good, take the middle one.
    return int(np.flatnonzero(np.isclose(variance, variance.max())).mean())


def otsu_threshold(rgb: np.ndarray, invert: bool = False) -> np.ndarray:
    """Black and white image: white = brighter than the Otsu threshold."""
    gray = luminance(rgb)
    mask = np.round(gray * 255) > otsu_level(gray)
    if invert:
        mask = ~mask
    return np.repeat(mask[..., None], 3, axis=2).astype(np.float64)


# ----------------------------------------------------------------------------
# Parameter widgets
# ----------------------------------------------------------------------------
class BaseParamsWidget(QWidget):
    """Shows a short description and the parameters of one operation."""
    description = ""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.form = QVBoxLayout(self)
        self.form.setContentsMargins(0, 0, 0, 0)
        text = QLabel(self.description)
        text.setWordWrap(True)
        text.setStyleSheet("font-style: italic; color: gray;")
        self.form.addWidget(text)
        self.add_inputs()
        self.form.addStretch()

    def add_number(self, label, low, high, value, step):
        """Adds a number field. Whole numbers get a QSpinBox."""
        box = QSpinBox() if isinstance(value, int) else QDoubleSpinBox()
        box.setRange(low, high)
        box.setSingleStep(step)
        box.setValue(value)
        self.form.addWidget(QLabel(label))
        self.form.addWidget(box)
        return box

    def add_inputs(self):
        raise NotImplementedError

    def get_params(self) -> dict:
        raise NotImplementedError


class ClaheParamsWidget(BaseParamsWidget):
    description = "Brings out detail in dark and flat areas, tile by tile."

    def add_inputs(self):
        self.tiles = self.add_number("Tiles per side (2-32):", 2, 32, 8, 1)
        self.clip = self.add_number("Clip limit (1 = weak, 10 = strong):", 1.0, 10.0, 2.0, 0.5)

    def get_params(self) -> dict:
        return {"tiles": self.tiles.value(), "clip_limit": self.clip.value()}


class DehazeParamsWidget(BaseParamsWidget):
    description = "Removes haze or fog. Works best on colour photos taken outside."

    def add_inputs(self):
        self.strength = self.add_number("Strength (0-1):", 0.0, 1.0, 0.9, 0.05)
        self.radius = self.add_number("Window radius (pixels):", 1, 30, 7, 1)

    def get_params(self) -> dict:
        return {"strength": self.strength.value(), "radius": self.radius.value()}


class LowLightParamsWidget(BaseParamsWidget):
    description = "Brightens dark photos: invert, remove 'haze', invert back."

    def add_inputs(self):
        self.strength = self.add_number("Strength (0-1):", 0.0, 1.0, 0.8, 0.05)

    def get_params(self) -> dict:
        return {"strength": self.strength.value()}


class BilateralParamsWidget(BaseParamsWidget):
    description = "Removes noise but keeps edges sharp."

    def add_inputs(self):
        self.space = self.add_number("Sigma space (pixels):", 0.5, 5.0, 2.0, 0.5)
        self.color = self.add_number("Sigma colour (0.01-1):", 0.01, 1.0, 0.2, 0.02)

    def get_params(self) -> dict:
        return {"sigma_space": self.space.value(), "sigma_color": self.color.value()}


class OtsuParamsWidget(BaseParamsWidget):
    description = "Separates objects from the background. The threshold is found automatically."

    def add_inputs(self):
        self.invert = QCheckBox("Invert (dark objects become white)")
        self.form.addWidget(self.invert)

    def get_params(self) -> dict:
        return {"invert": self.invert.isChecked()}


# Name in the menu -> (parameter widget, function)
OPERATIONS = {
    "CLAHE (Local Contrast)": (ClaheParamsWidget, clahe),
    "Dehaze (Dark Channel Prior)": (DehazeParamsWidget, dehaze),
    "Low-Light Boost": (LowLightParamsWidget, low_light_boost),
    "Bilateral Filter (Denoise)": (BilateralParamsWidget, bilateral_filter),
    "Otsu Threshold": (OtsuParamsWidget, otsu_threshold),
}


class DimitriKovzanadzeControlsWidget(QWidget):
    process_requested = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<h3>Control Panel</h3>"))
        layout.addWidget(QLabel("Operation:"))

        self.operation_selector = QComboBox()
        self.params_stack = QStackedWidget()
        for name, (widget_class, _) in OPERATIONS.items():
            self.operation_selector.addItem(name)
            self.params_stack.addWidget(widget_class())
        self.operation_selector.currentIndexChanged.connect(self.params_stack.setCurrentIndex)

        self.apply_button = QPushButton("Apply Processing")
        self.apply_button.clicked.connect(self._on_apply_clicked)

        layout.addWidget(self.operation_selector)
        layout.addWidget(self.params_stack)
        layout.addWidget(self.apply_button)

    def _on_apply_clicked(self):
        params = self.params_stack.currentWidget().get_params()
        params["operation"] = self.operation_selector.currentText()
        self.process_requested.emit(params)


# ----------------------------------------------------------------------------
# The module
# ----------------------------------------------------------------------------
class DimitriKovzanadzeImageModule(IImageModule):

    def get_name(self) -> str:
        return "Dimitri Kovzanadze Module"

    def get_supported_formats(self) -> list[str]:
        return ["png", "jpg", "jpeg", "bmp", "gif", "tif", "tiff"]

    def create_control_widget(self, parent=None, module_manager=None) -> QWidget:
        # The main window deletes the old panel when the user switches modules,
        # so a new one is created every time.
        widget = DimitriKovzanadzeControlsWidget(parent)
        if module_manager is not None:
            widget.process_requested.connect(module_manager.apply_processing_to_current_image)
        return widget

    def load_image(self, file_path: str):
        """Loads an image as 8-bit RGB, so all operations get the same format."""
        try:
            image = np.asarray(iio.imread(file_path, index=0))
            if image.ndim == 2:
                image = image[..., None]
            if image.ndim != 3 or image.shape[2] > 4:
                raise ValueError(f"unsupported image shape {image.shape}")

            image = to_float(image)
            if image.shape[2] in (2, 4):  # transparent pixels become white
                alpha = image[..., -1:]
                image = image[..., :-1] * alpha + (1 - alpha)
            if image.shape[2] == 1:
                image = np.repeat(image, 3, axis=2)

            # Shrink very big photos by taking the mean of small blocks.
            factor = -(-max(image.shape[:2]) // MAX_SIDE)
            if factor > 1 and min(image.shape[:2]) >= factor:
                height, width = (side // factor for side in image.shape[:2])
                blocks = image[:height * factor, :width * factor]
                image = blocks.reshape(height, factor, width, factor, 3).mean(axis=(1, 3))

            metadata = {
                "name": os.path.basename(file_path),
                # Fixed display range, so both viewers show the real brightness.
                "contrast_limits": (0, 255),
            }
            return True, np.round(image * 255).astype(np.uint8), metadata, None
        except Exception as error:
            print(f"Error loading image {file_path}: {error}")
            return False, None, {}, None

    def process_image(self, image_data: np.ndarray, metadata: dict, params: dict) -> np.ndarray:
        params = dict(params or {})
        operation = params.pop("operation", None)
        if operation not in OPERATIONS:
            return image_data
        function = OPERATIONS[operation][1]

        # The image may come from another module: grey, (1, H, W), RGB or RGBA.
        image = to_float(image_data)
        if image.ndim == 3 and image.shape[2] in (3, 4):
            result = image.copy()
            result[..., :3] = function(image[..., :3], **params)
        elif image.squeeze().ndim == 2:
            rgb = np.repeat(image.squeeze()[..., None], 3, axis=2)
            result = luminance(function(rgb, **params)).reshape(image.shape)
        else:
            print(f"Unsupported image shape {image_data.shape}")
            return image_data
        return from_float(result, like=image_data)
