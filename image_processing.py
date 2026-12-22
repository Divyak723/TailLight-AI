import cv2
import numpy as np
import time

from skimage.feature import graycomatrix, graycoprops
from skimage.metrics import peak_signal_noise_ratio


# ==================================================
# 1. IMAGE ACQUISITION AND PREPROCESSING
# ==================================================

def preprocess_image(image):

    if image is None:
        raise ValueError("Invalid image")

    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if image.dtype != np.uint8:
        raise ValueError("Only 8-bit images are supported")

    image = cv2.resize(
        image, (64, 64),
        interpolation=cv2.INTER_AREA
    )

    return image


# ==================================================
# 2. IMAGE ENHANCEMENT
# ==================================================

def histogram_equalization(image):
    return cv2.equalizeHist(image)


def gaussian_filter(image, kernel_size=3):
    return cv2.GaussianBlur(
        image, (kernel_size, kernel_size), 0
    )


def median_filter(image, kernel_size=3):
    return cv2.medianBlur(image, kernel_size)


def sharpen_image(image):

    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])

    return cv2.filter2D(image, -1, kernel)


def get_histogram(image):

    histogram = cv2.calcHist(
        [image], [0], None, [256], [0, 256]
    )

    return histogram.flatten().astype(int).tolist()


# ==================================================
# 3. FREQUENCY DOMAIN ANALYSIS
# ==================================================

def fft_spectrum(image):

    f = np.fft.fft2(image)
    fshift = np.fft.fftshift(f)

    spectrum = 20 * np.log1p(np.abs(fshift))

    return cv2.normalize(
        spectrum, None, 0, 255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)


def frequency_filter(image, radius=10, filter_type="low"):

    fshift = np.fft.fftshift(
        np.fft.fft2(image)
    )

    rows, cols = image.shape
    crow, ccol = rows // 2, cols // 2

    y, x = np.ogrid[:rows, :cols]

    mask = (
        (x - ccol)**2 + (y - crow)**2
        <= radius**2
    )

    if filter_type == "high":
        mask = ~mask

    filtered = np.fft.ifft2(
        np.fft.ifftshift(fshift * mask)
    ).real

    if filter_type == "high":
        filtered = np.abs(filtered)

        return cv2.normalize(
            filtered, None, 0, 255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

    return np.clip(filtered, 0, 255).astype(np.uint8)


# ==================================================
# 4. JPEG IMAGE COMPRESSION
# ==================================================

def jpeg_compression(image, quality=50):

    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, quality]
    )

    if not success:
        raise ValueError("Compression failed")

    decoded = cv2.imdecode(
        encoded, cv2.IMREAD_GRAYSCALE
    )

    mse = np.mean(
        (image.astype(float) -
         decoded.astype(float))**2
    )

    psnr = (
        peak_signal_noise_ratio(
            image, decoded, data_range=255
        )
        if mse > 0 else None
    )

    metrics = {
        "JPEG Quality": quality,
        "Original Size (Bytes)": int(image.nbytes),
        "Compressed Size (Bytes)": int(encoded.nbytes),
        "Compression Ratio": round(
            image.nbytes / encoded.nbytes, 4
        ),
        "MSE": round(float(mse), 4),
        "PSNR (dB)": (
            round(float(psnr), 4)
            if psnr is not None else "Infinity"
        )
    }

    return decoded, metrics


# ==================================================
# 5. IMAGE SEGMENTATION
# ==================================================

def otsu_thresholding(image):

    threshold, binary = cv2.threshold(
        image, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return binary, float(threshold)


def canny_edge_detection(image, low=50, high=150):

    return cv2.Canny(image, low, high)


def sobel_edge_detection(image):

    sobel_x = cv2.Sobel(
        image, cv2.CV_64F, 1, 0, ksize=3
    )

    sobel_y = cv2.Sobel(
        image, cv2.CV_64F, 0, 1, ksize=3
    )

    return cv2.convertScaleAbs(
        cv2.magnitude(sobel_x, sobel_y)
    )


# ==================================================
# 6. MORPHOLOGICAL OPERATIONS
# ==================================================

def morphological_operation(
    image, operation="closing", kernel_size=3
):

    kernel = np.ones(
        (kernel_size, kernel_size), np.uint8
    )

    if operation == "erosion":
        return cv2.erode(image, kernel)

    elif operation == "dilation":
        return cv2.dilate(image, kernel)

    elif operation == "opening":
        return cv2.morphologyEx(
            image, cv2.MORPH_OPEN, kernel
        )

    elif operation == "closing":
        return cv2.morphologyEx(
            image, cv2.MORPH_CLOSE, kernel
        )

    raise ValueError("Invalid morphological operation")


# ==================================================
# 7. REGION-BASED ANALYSIS
# ==================================================

def connected_components(image):

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            image, connectivity=8
        )
    )

    colored = np.zeros(
        (*image.shape, 3), dtype=np.uint8
    )

    rng = np.random.default_rng(42)

    for label in range(1, num_labels):

        color = rng.integers(
            50, 256, size=3, dtype=np.uint8
        )

        colored[labels == label] = color

    return colored, num_labels - 1


# ==================================================
# 8. SHAPE FEATURE EXTRACTION
# ==================================================

def extract_shape_features(mask):

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    area = cv2.countNonZero(mask)

    perimeter = sum(
        cv2.arcLength(c, True) for c in contours
    )

    x, y, w, h = cv2.boundingRect(mask)

    aspect_ratio = w / h if h > 0 else 0

    circularity = (
        4 * np.pi * area / perimeter**2
        if perimeter > 0 else 0
    )

    extent = area / (w * h) if w * h > 0 else 0

    return {
        "Area": area,
        "Perimeter": perimeter,
        "Aspect Ratio": aspect_ratio,
        "Circularity": circularity,
        "Extent": extent
    }


# ==================================================
# 9. HU MOMENTS
# ==================================================

def extract_hu_moments(mask):

    moments = cv2.moments(
        mask, binaryImage=True
    )

    hu = cv2.HuMoments(moments).flatten()

    hu = -np.sign(hu) * np.log10(
        np.abs(hu) + 1e-10
    )

    return {
        f"Hu_{i+1}": float(value)
        for i, value in enumerate(hu)
    }


# ==================================================
# 10. GLCM TEXTURE FEATURES
# ==================================================

def extract_texture_features(image):

    glcm = graycomatrix(
        image,
        distances=[1],
        angles=[0, np.pi / 2],
        levels=256,
        symmetric=True,
        normed=True
    )

    properties = [
        "contrast",
        "dissimilarity",
        "homogeneity",
        "energy",
        "correlation",
        "ASM"
    ]

    return {
        prop: float(graycoprops(glcm, prop).mean())
        for prop in properties
    }


# ==================================================
# 11. COMPLETE FEATURE EXTRACTION PIPELINE
# ==================================================

def extract_features(image):

    filtered = cv2.medianBlur(image, 3)

    _, mask = cv2.threshold(
        filtered, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), np.uint8)
    )

    features = {
        **extract_shape_features(mask),
        **extract_hu_moments(mask),
        **extract_texture_features(filtered)
    }

    return features


# ==================================================
# 12. IMAGE QUALITY EVALUATION
# ==================================================

def evaluate_image(original, processed):

    if processed.ndim == 3:
        processed = cv2.cvtColor(
            processed, cv2.COLOR_BGR2GRAY
        )

    mse = np.mean(
        (original.astype(float) -
         processed.astype(float))**2
    )

    psnr = (
        peak_signal_noise_ratio(
            original, processed, data_range=255
        )
        if mse > 0 else None
    )

    return {
        "MSE": round(float(mse), 4),
        "PSNR (dB)": (
            round(float(psnr), 4)
            if psnr is not None else "Infinity"
        )
    }