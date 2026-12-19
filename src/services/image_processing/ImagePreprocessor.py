import cv2

def grayscale(image):

    """Convert a BGR image to grayscale or copy an existing grayscale image.

    Args:
        image: Grayscale or BGR input array.

    Returns:
        A new two-dimensional grayscale image.
    """
    if image.ndim == 2:
        return image.copy()

    return cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)

def gaussian_filter(image, kernel_size=3):

    """Smooth an image with a Gaussian kernel.

    Args:
        image: Input array to blur.
        kernel_size: Positive odd width and height of the square kernel.

    Returns:
        The blurred image.
    """
    return cv2.GaussianBlur(image,(kernel_size, kernel_size),0)


def median_filter(image, kernel_size=3):

    """Reduce impulse noise with a median filter.

    Args:
        image: Input array to filter.
        kernel_size: Odd aperture size. Use a value greater than one for smoothing.

    Returns:
        The filtered image.
    """
    return cv2.medianBlur(image,kernel_size)


def adaptive_threshold(gray):

    """Binarize grayscale pixels with a local Gaussian threshold.

    Args:
        gray: Single-channel eight-bit image.

    Returns:
        A binary image with values 0 and 255, computed using a 31-pixel window and an
        offset of 11.
    """
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                cv2.THRESH_BINARY, 31, 11)

def otsu_threshold(gray):

    """Binarize an image using Otsu's global threshold selection.

    Args:
        gray: Single-channel grayscale image supported by OpenCV's Otsu mode.

    Returns:
        A pair containing the binary image and the selected threshold as a float.
    """
    threshold, binary = cv2.threshold(gray,0,255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return binary, float(threshold)

def apply_clahe(gray,clip_limit=2.0,tile_grid_size=(8, 8)):

    """Improve local contrast with contrast-limited adaptive histogram equalization.

    Args:
        gray: Single-channel eight-bit or sixteen-bit image.
        clip_limit: Threshold for clipping local histograms.
        tile_grid_size: Number of tiles across the image width and height.

    Returns:
        The contrast-enhanced grayscale image.
    """
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size
    )

    return clahe.apply(gray)
