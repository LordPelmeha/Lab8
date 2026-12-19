import cv2
import numpy as np

MAX_SIDE = 480
NFEATURES = 800

def _preprocess(image_gray, max_side=MAX_SIDE):
    h, w = image_gray.shape
    scale = max_side / max(h, w)
    if scale < 1:
        image_gray = cv2.resize(
            image_gray, (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )
    return image_gray

def root_sift(des):
    des = des.astype(np.float32)
    des /= (np.sum(np.abs(des), axis=1, keepdims=True) + 1e-7)
    des = np.maximum(des, 0)
    des = np.sqrt(des)
    return des.astype(np.float32)

def extract_sift(image_gray, nfeatures=NFEATURES, max_side=MAX_SIDE):
    img = _preprocess(image_gray, max_side)
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    kp, des = sift.detectAndCompute(img, None)
    if des is None or len(des) == 0:
        return None
    return root_sift(des)

def encode_image(pil_image, kmeans, nfeatures=NFEATURES, max_side=MAX_SIDE):
    """PIL.Image → L2-нормированная RootSIFT BoVW гистограмма."""
    gray = np.array(pil_image.convert("L"))
    des = extract_sift(gray, nfeatures=nfeatures, max_side=max_side)
    if des is None:
        return None
    labels = kmeans.predict(des)
    hist = np.bincount(labels, minlength=kmeans.n_clusters).astype(np.float32)
    n = np.linalg.norm(hist)
    if n > 0:
        hist /= n
    return hist