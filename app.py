import io
import json
import os
import re
import time
from collections import OrderedDict
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
CELEB_MODEL_PATH = MODELS_DIR / "celebrity_classifier.npz"
FERPLUS_PATH = ROOT / "emotion-ferplus-8.onnx"

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)


def _ensure_model_file(path: Path, url: str, min_bytes: int = 100_000) -> bool:
    if path.exists() and path.stat().st_size >= min_bytes:
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        req = Request(url, headers={"User-Agent": "GSK-Raga-System/2.0"})
        with urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
        if tmp.stat().st_size < min_bytes:
            tmp.unlink(missing_ok=True)
            return False
        tmp.replace(path)
        return True
    except Exception:
        tmp.unlink(missing_ok=True)
        return False


def _ensure_sface_model() -> bool:
    ok_yunet = _ensure_model_file(YUNET_PATH, YUNET_URL, min_bytes=100_000)
    ok_sface = _ensure_model_file(SFACE_PATH, SFACE_URL, min_bytes=10_000_000)
    return ok_yunet and ok_sface

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
MAX_CACHE_SIZE = 128
CACHE_TTL_SECONDS = 600

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

_emotion_model = None
_hero_model = None
_class_indices = None
_spotify = None
_emotion_onnx = None
_yunet_detector = None
_sface_recognizer = None
_celeb_classifier = None
_track_cache: OrderedDict[str, tuple[float, list[dict]]] = OrderedDict()

EMOTION_LABELS = {
    "angry": "Angry",
    "disgusted": "Disgust",
    "disgust": "Disgust",
    "fear": "Fearful",
    "fearful": "Fearful",
    "happy": "Happy",
    "neutral": "Neutral",
    "sad": "Sad",
    "surprise": "Surprise",
    "surprised": "Surprise",
}
CANONICAL_EMOTION_LABELS = (
    "Angry", "Disgust", "Fearful", "Happy", "Neutral", "Sad", "Surprise"
)
# FER+ model outputs 8 logits: Neutral, Happy, Surprise, Sad, Angry, Disgust, Fear, Contempt.
# Contempt (index 7) is merged into Neutral so only canonical 7 emotions are exposed.
FERPLUS_LABELS = (
    "Neutral", "Happy", "Surprise", "Sad",
    "Angry", "Disgust", "Fearful", "Neutral"
)

CELEBRITY_DISPLAY = {
    "Akhil": "Akhil Akkineni",
    "Allu_Arjun": "Allu Arjun",
    "Anushka_Shetty": "Anushka Shetty",
    "Bala_Krishna": "Nandamuri Balakrishna",
    "Bellamkonda_Sreenivas": "Bellamkonda Sreenivas",
    "Chiranjeevi": "Chiranjeevi",
    "Gopi_Chand": "Gopichand",
    "Jr_NTR": "Jr NTR",
    "Kajal_Aggarwal": "Kajal Aggarwal",
    "Mahesh_Babu": "Mahesh Babu",
    "Naga_Chaitanya": "Naga Chaitanya",
    "Nagarjuna": "Nagarjuna Akkineni",
    "Nani": "Nani",
    "Nithiin": "Nithiin",
    "Pawan_Kalyan": "Pawan Kalyan",
    "Prabhas": "Prabhas",
    "Rakul_Preet_Singh": "Rakul Preet Singh",
    "Ram_Charan": "Ram Charan",
    "Ram_Pothineni": "Ram Pothineni",
    "Ravi_Teja": "Ravi Teja",
    "Sai_Pallavi": "Sai Pallavi",
    "Sudheer_Babu": "Sudheer Babu",
    "Tamannaah": "Tamannaah Bhatia",
    "Uday_Kiran": "Uday Kiran",
    "Varun_Tej": "Varun Tej",
    "Venkatesh": "Venkatesh",
    "Vijay_Deverakonda": "Vijay Deverakonda",
}

# Targeted fallback queries for celebrities whose plain names collide with composers/singers
# or return sparse results on iTunes/Deezer.
CELEBRITY_QUERY_HINTS = {
    "Akhil": ["Akhil Akkineni Most Eligible Bachelor Telugu", "Hello Akhil Telugu"],
    "Allu_Arjun": ["Allu Arjun Ala Vaikunthapurramuloo", "Pushpa The Rise Telugu"],
    "Anushka_Shetty": ["Baahubali Telugu", "Mirchi Telugu"],
    "Bala_Krishna": ["Veera Simha Reddy Telugu", "Akhanda Telugu"],
    "Bellamkonda_Sreenivas": ["Jaya Janaki Nayaka Telugu", "Alludu Seenu Telugu"],
    "Chiranjeevi": ["Waltair Veerayya Telugu", "Khaidi No 150 Telugu"],
    "Gopi_Chand": ["Seetimaarr Telugu", "Viswam Gopichand Telugu"],
    "Jr_NTR": ["Devara Part 1 Telugu", "RRR Telugu"],
    "Kajal_Aggarwal": ["Magadheera Telugu", "Darling Telugu"],
    "Mahesh_Babu": ["Guntur Kaaram Telugu", "Sarkaru Vaari Paata Telugu"],
    "Naga_Chaitanya": ["Love Story Telugu", "Ye Maaya Chesave Telugu", "Thandel Telugu"],
    "Nagarjuna": ["Manam Telugu", "Soggade Chinni Nayana Telugu"],
    "Nani": ["Hi Nanna Telugu", "Dasara Telugu"],
    "Nithiin": ["Bheeshma Telugu", "Ishq Telugu"],
    "Pawan_Kalyan": ["Gabbar Singh Telugu", "Bheemla Nayak Telugu"],
    "Prabhas": ["Baahubali The Beginning Telugu", "Kalki 2898 AD Telugu", "Mirchi Telugu"],
    "Rakul_Preet_Singh": ["Sarrainodu Telugu", "Dhruva Telugu"],
    "Ram_Charan": ["Rangasthalam Telugu", "RRR Telugu", "Game Changer Telugu"],
    "Ram_Pothineni": ["iSmart Shankar Telugu", "Skanda Telugu"],
    "Ravi_Teja": ["Dhamaka Telugu", "Krack Telugu"],
    "Sai_Pallavi": ["Fidaa Telugu", "Shyam Singha Roy Telugu", "Love Story Telugu"],
    "Sudheer_Babu": ["Sammohanam Telugu", "Sridevi Soda Center Telugu"],
    "Tamannaah": ["Baahubali Telugu", "F2 Fun and Frustration Telugu"],
    "Uday_Kiran": ["Manasantha Nuvve Telugu", "Nuvvu Nenu Telugu"],
    "Varun_Tej": ["Fidaa Telugu", "Gaddalakonda Ganesh Telugu"],
    "Venkatesh": ["F2 Fun and Frustration Telugu", "Venky Mama Telugu"],
    "Vijay_Deverakonda": ["Geetha Govindam Telugu", "Arjun Reddy Telugu"],
}

EMOTION_LANGUAGE_QUERIES = {
    "Telugu": {
        "Happy": ["Ala Vaikunthapurramuloo Telugu", "Devi Sri Prasad Telugu"],
        "Sad": ["Sid Sriram Telugu", "Sita Ramam Telugu"],
        "Angry": ["Akhanda Thaman Telugu", "Devara Anirudh Telugu"],
        "Neutral": ["Geetha Govindam Telugu", "Hi Nanna Telugu"],
        "Surprise": ["Guntur Kaaram Telugu", "Dhamaka Telugu"],
        "Fearful": ["Salaar Cease Fire Telugu", "Vikram Telugu Anirudh"],
        "Disgust": ["iSmart Shankar Telugu", "Rangasthalam Telugu"],
    },
    "Hindi": {
        "Happy": ["Yeh Jawaani Hai Deewani Hindi", "Badshah party Hindi"],
        "Sad": ["Arijit Singh sad Hindi", "Aashiqui 2 Hindi"],
        "Angry": ["Rockstar Sadda Haq Hindi", "Gully Boy Apna Time Hindi"],
        "Neutral": ["Atif Aslam romantic Hindi", "Shershaah Hindi"],
        "Surprise": ["Pathaan Hindi", "War Ghungroo Hindi"],
        "Fearful": ["Padmaavat Khalibali Hindi", "Animal Hindi"],
        "Disgust": ["Bajirao Mastani Malhari Hindi", "Sultan Hindi"],
    },
    "English": {
        "Happy": ["Pharrell Williams Happy", "Dua Lipa Levitating"],
        "Sad": ["Adele Someone Like You", "Coldplay Fix You"],
        "Angry": ["Linkin Park Numb", "Imagine Dragons Believer"],
        "Neutral": ["Ed Sheeran Perfect", "Post Malone Sunflower"],
        "Surprise": ["Sabrina Carpenter Espresso", "Harry Styles As It Was"],
        "Fearful": ["Billie Eilish bad guy", "Twenty One Pilots Heathens"],
        "Disgust": ["Eminem Lose Yourself", "Kendrick Lamar HUMBLE"],
    },
}

# Last-resort curated real hits if all external APIs are temporarily unreachable.
CURATED_FALLBACK_SONGS = {
    ("Telugu", "Happy"): [
        ("Naatu Naatu", "Rahul Sipligunj, Kaala Bhairava"),
        ("Butta Bomma", "Armaan Malik"),
        ("Ramuloo Ramulaa", "Anurag Kulkarni, Mangli"),
        ("Oo Antava", "Indravathi Chauhan"),
        ("Chuttamalle", "Shilpa Rao, Anirudh Ravichander"),
    ],
    ("Telugu", "Sad"): [
        ("Nuvvunte Naa Jathaga", "Sid Sriram"),
        ("Undiporaadhey", "Sid Sriram"),
        ("Adiga Adiga", "Sid Sriram"),
        ("Yemito", "Haricharan"),
        ("Priyathama Priyathama", "Chinmayi Sripada"),
    ],
    ("Telugu", "Angry"): [
        ("Jai Balayya Mass Anthem", "S.S. Thaman"),
        ("Sound of Salaar", "Ravi Basrur"),
        ("Ayudha Pooja", "Anirudh Ravichander"),
        ("Beast Mode", "Anirudh Ravichander"),
        ("Bheemla Nayak Title Song", "S.S. Thaman"),
    ],
    ("Telugu", "Neutral"): [
        ("Samajavaragamana", "Sid Sriram"),
        ("Inkem Inkem Inkem Kaavaale", "Sid Sriram"),
        ("Nee Kallu Neeli Samudram", "Javed Ali"),
        ("Manohari", "Mohana Bhogaraju"),
        ("Kalaavathi", "Sid Sriram"),
    ],
    ("Telugu", "Surprise"): [
        ("Kissik", "Sublahshini, DSP"),
        ("Jaragandi", "Daler Mehndi, Sunidhi Chauhan"),
        ("Kurchi Madathapetti", "Sahithi Chaganti"),
        ("Peelings", "Shankarr Babu"),
        ("Srivalli", "Sid Sriram"),
    ],
    ("Telugu", "Fearful"): [
        ("Dosti", "Vedala Hemachandra"),
        ("Komuram Bheemudo", "Kaala Bhairava"),
        ("Wrath of Salaar", "Ravi Basrur"),
        ("Vikram Title Track", "Anirudh Ravichander"),
        ("Rama Rama", "Kala Bhairava"),
    ],
    ("Telugu", "Disgust"): [
        ("Pushpa Pushpa", "Nakash Aziz"),
        ("Srivalli Mass", "Devi Sri Prasad"),
        ("Seeti Maar", "Jaspreet Jasz"),
        ("iSmart Shankar", "Anurag Kulkarni"),
        ("Blockbuster", "Shreya Ghoshal"),
    ],
    ("Hindi", "Happy"): [
        ("Kesariya", "Arijit Singh"),
        ("Badtameez Dil", "Benny Dayal"),
        ("Kala Chashma", "Amar Arshi, Badshah"),
        ("Gallan Goodiyaan", "Yashita Sharma"),
        ("Kar Gayi Chull", "Badshah, Neha Kakkar"),
    ],
    ("Hindi", "Sad"): [
        ("Channa Mereya", "Arijit Singh"),
        ("Tum Hi Ho", "Arijit Singh"),
        ("Agar Tum Saath Ho", "Alka Yagnik, Arijit Singh"),
        ("Kabira", "Tochi Raina, Rekha Bhardwaj"),
        ("Tujhe Kitna Chahne Lage", "Arijit Singh"),
    ],
    ("Hindi", "Angry"): [
        ("Apna Time Aayega", "Ranveer Singh"),
        ("Zinda", "Siddharth Mahadevan"),
        ("Sadda Haq", "Mohit Chauhan"),
        ("Sultan", "Sukhwinder Singh"),
        ("Brothers Anthem", "Vishal Dadlani"),
    ],
    ("Hindi", "Neutral"): [
        ("Raataan Lambiyan", "Jubin Nautiyal, Asees Kaur"),
        ("Ilahi", "Arijit Singh"),
        ("Kun Faya Kun", "A.R. Rahman"),
        ("Pehli Nazar Mein", "Atif Aslam"),
        ("Khairiyat", "Arijit Singh"),
    ],
    ("Hindi", "Surprise"): [
        ("Jhoome Jo Pathaan", "Arijit Singh, Sukriti Kakar"),
        ("Tauba Tauba", "Karan Aujla"),
        ("Ghungroo", "Arijit Singh, Shilpa Rao"),
        ("Nashe Si Chadh Gayi", "Arijit Singh"),
        ("London Thumakda", "Labh Janjua"),
    ],
    ("Hindi", "Fearful"): [
        ("Aarambh Hai Prachand", "Piyush Mishra"),
        ("Khalibali", "Shivam Pathak"),
        ("Teri Mitti", "B Praak"),
        ("Rakt Charitra", "Wajid"),
        ("Dangal", "Daler Mehndi"),
    ],
    ("Hindi", "Disgust"): [
        ("Kar Har Maidaan Fateh", "Sukhwinder Singh"),
        ("Malhari", "Vishal Dadlani"),
        ("Bhaag DK Bose", "Ram Sampath"),
        ("Sher Aaya Sher", "Divine"),
        ("Aila Re Aillaa", "Daler Mehndi"),
    ],
    ("English", "Happy"): [
        ("Happy", "Pharrell Williams"),
        ("Uptown Funk", "Mark Ronson, Bruno Mars"),
        ("Blinding Lights", "The Weeknd"),
        ("Can't Stop the Feeling!", "Justin Timberlake"),
        ("Levitating", "Dua Lipa"),
    ],
    ("English", "Sad"): [
        ("Someone Like You", "Adele"),
        ("Fix You", "Coldplay"),
        ("All I Want", "Kodaline"),
        ("Lovely", "Billie Eilish, Khalid"),
        ("Let Her Go", "Passenger"),
    ],
    ("English", "Angry"): [
        ("In the End", "Linkin Park"),
        ("Numb", "Linkin Park"),
        ("Believer", "Imagine Dragons"),
        ("Killing In The Name", "Rage Against The Machine"),
        ("Seven Nation Army", "The White Stripes"),
    ],
    ("English", "Neutral"): [
        ("Sunflower", "Post Malone, Swae Lee"),
        ("Yellow", "Coldplay"),
        ("Watermelon Sugar", "Harry Styles"),
        ("Perfect", "Ed Sheeran"),
        ("Shape of You", "Ed Sheeran"),
    ],
    ("English", "Surprise"): [
        ("Espresso", "Sabrina Carpenter"),
        ("As It Was", "Harry Styles"),
        ("Shake It Off", "Taylor Swift"),
        ("Dynamite", "BTS"),
        ("Flowers", "Miley Cyrus"),
    ],
    ("English", "Fearful"): [
        ("Bad Guy", "Billie Eilish"),
        ("Bury a Friend", "Billie Eilish"),
        ("Radioactive", "Imagine Dragons"),
        ("Heathens", "Twenty One Pilots"),
        ("Demons", "Imagine Dragons"),
    ],
    ("English", "Disgust"): [
        ("Lose Yourself", "Eminem"),
        ("Without Me", "Eminem"),
        ("Humble", "Kendrick Lamar"),
        ("Stronger", "Kanye West"),
        ("Thunder", "Imagine Dragons"),
    ],
}

SUPPORTED_LANGUAGES = ("Telugu", "Hindi", "English")
COUNTRY_FOR_LANGUAGE = {
    "Telugu": "IN",
    "Hindi": "IN",
    "English": "US",
}


def _build_label_lookup(labels):
    return {int(index): name for name, index in labels.items()}


def _display_celebrity_name(key: str) -> str:
    if key in CELEBRITY_DISPLAY:
        return CELEBRITY_DISPLAY[key]
    return key.replace("_", " ").strip()


def _l2_normalize(vec):
    import numpy as np
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-8 else vec


def _decode_uploaded_image(file_storage):
    """Read an uploaded image stream respecting EXIF orientation into BGR ndarray."""
    import cv2
    import numpy as np

    raw = file_storage.read()
    if not raw:
        raise ValueError("The uploaded image is empty.")
    try:
        pil_img = Image.open(io.BytesIO(raw))
        pil_img = ImageOps.exif_transpose(pil_img)
        pil_img = pil_img.convert("RGB")
    except Exception:
        data = np.frombuffer(raw, np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise ValueError("The uploaded image could not be read.")
        return bgr
    rgb = np.array(pil_img, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _load_class_indices():
    global _class_indices
    if _class_indices is None:
        if CELEB_MODEL_PATH.exists():
            import numpy as np
            data = np.load(CELEB_MODEL_PATH, allow_pickle=True)
            _class_indices = {str(cls): idx for idx, cls in enumerate(data["classes"])}
        else:
            import numpy as np
            _class_indices = np.load(
                ROOT / "class_indices.npy", allow_pickle=True
            ).item()
    return _class_indices


def _load_yunet():
    global _yunet_detector
    if _yunet_detector is None:
        if not YUNET_PATH.exists():
            _ensure_model_file(YUNET_PATH, YUNET_URL, min_bytes=100_000)
        if YUNET_PATH.exists():
            import cv2
            _yunet_detector = cv2.FaceDetectorYN.create(
                str(YUNET_PATH), "", (320, 320), 0.45, 0.3, 5000
            )
    return _yunet_detector


def _load_sface():
    global _sface_recognizer
    if _sface_recognizer is None:
        if not SFACE_PATH.exists():
            _ensure_model_file(SFACE_PATH, SFACE_URL, min_bytes=10_000_000)
        if SFACE_PATH.exists():
            import cv2
            _sface_recognizer = cv2.FaceRecognizerSF.create(str(SFACE_PATH), "")
    return _sface_recognizer


def _load_celeb_classifier():
    global _celeb_classifier
    if _celeb_classifier is None and CELEB_MODEL_PATH.exists():
        import numpy as np
        data = np.load(CELEB_MODEL_PATH, allow_pickle=True)
        _celeb_classifier = {
            "W": data["W"].astype(np.float32),
            "b": data["b"].astype(np.float32),
            "centroids": data["centroids"].astype(np.float32),
            "scale": float(data["scale"][0]),
            "classes": [str(c) for c in data["classes"]],
        }
    return _celeb_classifier


def _detect_faces_yunet(image_bgr):
    """Detect faces using YuNet; returns numpy array of rows sorted largest-first."""
    detector = _load_yunet()
    if detector is None or image_bgr is None or image_bgr.size == 0:
        return None
    h, w = image_bgr.shape[:2]
    # Limit extreme resolutions for fast, accurate detection on Render CPU
    max_side = max(h, w)
    resize_scale = 1.0
    work = image_bgr
    if max_side > 1024:
        resize_scale = 1024.0 / max_side
        import cv2
        work = cv2.resize(
            image_bgr, (int(w * resize_scale), int(h * resize_scale))
        )
    wh, ww = work.shape[:2]
    detector.setInputSize((ww, wh))
    _, faces = detector.detect(work)
    if faces is None or len(faces) == 0:
        return None
    if resize_scale != 1.0:
        inv = 1.0 / resize_scale
        faces = faces.copy()
        faces[:, :14] *= inv
    # Sort largest face area first
    order = sorted(
        range(len(faces)), key=lambda i: float(faces[i][2]) * float(faces[i][3]), reverse=True
    )
    return faces[order]


def _extract_face_candidates_from_array(image_array):
    import cv2
    if image_array is None or image_array.size == 0:
        return []

    gray = image_array
    if len(image_array.shape) == 3:
        gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)

    # Prefer YuNet when available
    faces = _detect_faces_yunet(image_array) if len(image_array.shape) == 3 else None
    if faces is not None and len(faces) > 0:
        candidate_faces = []
        for row in faces[:6]:
            x, y, width, height = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            padding = int(max(width, height) * 0.2)
            x0 = max(0, x - padding)
            y0 = max(0, y - padding)
            x1 = min(image_array.shape[1], x + width + padding)
            y1 = min(image_array.shape[0], y + height + padding)
            crop = image_array[y0:y1, x0:x1]
            if crop.size:
                candidate_faces.append(crop)
        if candidate_faces:
            return candidate_faces

    cascade_path = (
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        return [image_array]

    candidate_faces = []
    for scale_factor, min_neighbors in ((1.1, 5), (1.08, 3), (1.05, 3)):
        detected = cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(40, 40),
        )
        if len(detected) == 0:
            continue
        for x, y, width, height in detected:
            padding = int(max(width, height) * 0.2)
            x0 = max(0, x - padding)
            y0 = max(0, y - padding)
            x1 = min(gray.shape[1], x + width + padding)
            y1 = min(gray.shape[0], y + height + padding)
            crop = image_array[y0:y1, x0:x1]
            if crop.size:
                candidate_faces.append(crop)
        break

    if not candidate_faces:
        return [image_array]
    return candidate_faces


def _softmax(logits):
    import numpy as np
    arr = np.asarray(logits, dtype=np.float32)
    arr = arr - np.max(arr)
    exp = np.exp(arr)
    return exp / (np.sum(exp) + 1e-12)


def _predict_celebrity_sface(image_bgr):
    """Predict celebrity from BGR image using YuNet + SFace + flip TTA."""
    import cv2
    import numpy as np

    recognizer = _load_sface()
    clf = _load_celeb_classifier()
    if recognizer is None or clf is None:
        return None

    faces = _detect_faces_yunet(image_bgr)
    aligned_candidates = []
    if faces is not None and len(faces) > 0:
        # Check up to 6 largest faces so collage/group photos match the celebrity
        for row in faces[:6]:
            aligned_candidates.append(recognizer.alignCrop(image_bgr, row))
        face_detected = True
    else:
        aligned_candidates.append(cv2.resize(image_bgr, (112, 112)))
        face_detected = False

    W = clf["W"]
    b = clf["b"]
    centroids = clf["centroids"]
    scale = clf["scale"]
    classes = clf["classes"]

    best_probs = None
    best_conf = -1.0
    for aligned in aligned_candidates:
        f_orig = _l2_normalize(recognizer.feature(aligned).flatten().astype(np.float32))
        f_flip = _l2_normalize(
            recognizer.feature(cv2.flip(aligned, 1)).flatten().astype(np.float32)
        )
        emb = _l2_normalize(f_orig + f_flip)

        p_lr = _softmax((emb * scale) @ W + b)
        p_cos = _softmax((emb @ centroids.T) * scale)
        probs = 0.75 * p_lr + 0.25 * p_cos
        top_conf = float(np.max(probs))
        if top_conf > best_conf:
            best_conf = top_conf
            best_probs = probs

    top_indices = np.argsort(-best_probs)[:3]
    best_idx = int(top_indices[0])
    hero_key = classes[best_idx]
    top_matches = [
        {
            "hero_key": classes[int(i)],
            "hero": _display_celebrity_name(classes[int(i)]),
            "confidence": round(float(best_probs[int(i)]), 4),
        }
        for i in top_indices
    ]
    return {
        "hero_key": hero_key,
        "hero": _display_celebrity_name(hero_key),
        "confidence": float(best_probs[best_idx]),
        "top_matches": top_matches,
        "face_detected": face_detected,
        "faces_checked": len(aligned_candidates),
        "model": "sface-onnx",
    }


def _predict_from_array(image_array):
    sface_result = _predict_celebrity_sface(image_array)
    if sface_result is not None:
        return sface_result["hero_key"], sface_result["confidence"]

    import cv2
    import numpy as np
    from tensorflow.keras.preprocessing import image as keras_image

    candidates = _extract_face_candidates_from_array(image_array)
    best_label = "Unknown"
    best_confidence = 0.0

    for candidate in candidates:
        if len(candidate.shape) == 3 and candidate.shape[2] == 3:
            rgb_image = cv2.cvtColor(candidate, cv2.COLOR_BGR2RGB)
        else:
            rgb_image = candidate

        pil_image = Image.fromarray(rgb_image.astype("uint8"))
        resized = pil_image.resize((224, 224))
        values = np.expand_dims(
            keras_image.img_to_array(resized) / 255.0, axis=0
        )
        predictions = _load_hero_model().predict(values, verbose=0)[0]
        label_by_index = _build_label_lookup(_load_class_indices())
        index = int(np.argmax(predictions))
        confidence = float(predictions[index])
        label = label_by_index.get(index, "Unknown")

        if confidence > best_confidence:
            best_confidence = confidence
            best_label = label

    return best_label, best_confidence


def _load_hero_model():
    global _hero_model
    if _hero_model is None:
        from tensorflow.keras.models import load_model
        _hero_model = load_model(ROOT / "hero_recognition.h5", compile=False)
    return _hero_model


def _load_emotion_model():
    global _emotion_model
    if _emotion_model is None:
        from tensorflow.keras.models import load_model
        _emotion_model = load_model(ROOT / "face_model.h5", compile=False)
    return _emotion_model


def _load_ferplus_model():
    global _emotion_onnx
    if _emotion_onnx is None:
        import onnxruntime as ort
        _emotion_onnx = ort.InferenceSession(
            str(FERPLUS_PATH),
            providers=["CPUExecutionProvider"],
        )
    return _emotion_onnx


def _predict_emotion_ferplus(gray_face):
    import cv2
    import numpy as np

    session = _load_ferplus_model()
    input_name = session.get_inputs()[0].name
    face64 = cv2.resize(gray_face, (64, 64)).astype(np.float32)
    # Average original + horizontal flip for more stable predictions across all angles
    batch_orig = face64[np.newaxis, np.newaxis, :, :]
    batch_flip = cv2.flip(face64, 1)[np.newaxis, np.newaxis, :, :]
    logits_orig = session.run(None, {input_name: batch_orig})[0][0]
    logits_flip = session.run(None, {input_name: batch_flip})[0][0]
    probs = 0.5 * (_softmax(logits_orig) + _softmax(logits_flip))

    merged: dict[str, float] = {label: 0.0 for label in CANONICAL_EMOTION_LABELS}
    for idx, prob in enumerate(probs):
        label = FERPLUS_LABELS[idx]
        merged[label] += float(prob)

    ranked = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)
    best_emotion, best_conf = ranked[0]
    return best_emotion, best_conf, {k: round(v, 4) for k, v in ranked}


def _predict_emotion(gray):
    import cv2
    import numpy as np

    model = _load_emotion_model()
    face = cv2.resize(gray, (48, 48)).astype("float32")
    prediction = model.predict(
        np.expand_dims(face, axis=(0, -1)), verbose=0
    )[0]
    index = int(np.argmax(prediction))
    return _emotion_labels_for_model(model)[index], float(prediction[index])


def _emotion_labels_for_model(model):
    labels_path = ROOT / "emotion_labels.json"
    if labels_path.exists():
        labels = [
            EMOTION_LABELS.get(name.lower(), name.title())
            for name in json.loads(labels_path.read_text(encoding="utf-8"))
        ]
    else:
        labels = list(CANONICAL_EMOTION_LABELS)
    output_count = int(model.output_shape[-1])
    if output_count != len(labels):
        raise RuntimeError(
            f"Emotion model has {output_count} outputs; "
            f"expected {len(labels)}."
        )
    return labels


def _get_spotify():
    global _spotify
    if _spotify is None:
        client_id = os.getenv("SPOTIPY_CLIENT_ID")
        client_secret = os.getenv("SPOTIPY_CLIENT_SECRET")
        if not client_id or not client_secret:
            raise RuntimeError(
                "Spotify credentials are not configured. Set "
                "SPOTIPY_CLIENT_ID and SPOTIPY_CLIENT_SECRET."
            )
        import spotipy
        from spotipy.oauth2 import SpotifyClientCredentials
        auth = SpotifyClientCredentials(
            client_id=client_id, client_secret=client_secret
        )
        _spotify = spotipy.Spotify(auth_manager=auth)
    return _spotify


def _track(item):
    images = item.get("album", {}).get("images", [])
    return {
        "name": item.get("name", "Unknown track"),
        "artist": ", ".join(
            artist.get("name", "Unknown artist")
            for artist in item.get("artists", [])
        ),
        "url": item.get("external_urls", {}).get("spotify", ""),
        "album_art": images[0]["url"] if images else "",
        "preview_url": item.get("preview_url"),
    }


def _dedupe_tracks(tracks, limit=12):
    seen = set()
    unique = []
    for t in tracks:
        name = re.sub(r"\s+", " ", (t.get("name") or "").strip().lower())
        name_core = re.sub(r"[\(\[].*?[\)\]]", "", name).strip()
        artist = (t.get("artist") or "").split(",")[0].split("&")[0].strip().lower()
        key = (name_core or name, artist)
        if not key[0] or key in seen:
            continue
        seen.add(key)
        unique.append(t)
        if len(unique) >= limit:
            break
    return unique


def _cache_get(key: str):
    item = _track_cache.get(key)
    if not item:
        return None
    ts, value = item
    if time.time() - ts > CACHE_TTL_SECONDS:
        _track_cache.pop(key, None)
        return None
    _track_cache.move_to_end(key)
    return value


def _cache_set(key: str, value: list[dict]):
    _track_cache[key] = (time.time(), value)
    _track_cache.move_to_end(key)
    while len(_track_cache) > MAX_CACHE_SIZE:
        _track_cache.popitem(last=False)


def _fetch_json(url: str, timeout: int = 10):
    req = Request(url, headers={"User-Agent": "GSK-Raga-System/2.0"})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def _itunes_search(query: str, limit: int = 15, country: str = "IN") -> list[dict]:
    endpoint = (
        f"https://itunes.apple.com/search?media=music&entity=song"
        f"&country={quote(country)}&limit={limit}&term={quote(query)}"
    )
    data = _fetch_json(endpoint, timeout=10)
    tracks = []
    for item in data.get("results", []):
        artist = item.get("artistName", "Unknown artist")
        name = item.get("trackName", "Unknown track")
        tracks.append({
            "name": name,
            "artist": artist,
            "url": "https://open.spotify.com/search/" + quote(f"{name} {artist}"),
            "album_art": item.get("artworkUrl100", "").replace("100x100", "300x300"),
            "preview_url": item.get("previewUrl"),
        })
    return tracks


def _deezer_search(query: str, limit: int = 15) -> list[dict]:
    endpoint = f"https://api.deezer.com/search?limit={limit}&q={quote(query)}"
    data = _fetch_json(endpoint, timeout=10)
    tracks = []
    for item in data.get("data", []):
        title = item.get("title", "Unknown track")
        artist = item.get("artist", {}).get("name", "Unknown artist")
        tracks.append({
            "name": title,
            "artist": artist,
            "url": "https://open.spotify.com/search/" + quote(f"{title} {artist}"),
            "album_art": item.get("album", {}).get("cover_medium", ""),
            "preview_url": item.get("preview"),
        })
    return tracks


def _spotify_tracks(query, limit=12, country="IN", fallback_queries=None):
    cache_key = f"{country}|{limit}|{query.lower()}"
    cached = _cache_get(cache_key)
    if cached:
        return cached

    # 1. Try official Spotify API when credentials are configured.
    if os.getenv("SPOTIPY_CLIENT_ID") and os.getenv("SPOTIPY_CLIENT_SECRET"):
        try:
            results = _get_spotify().search(q=query, type="track", limit=limit)
            tracks = _dedupe_tracks(
                [_track(item) for item in results.get("tracks", {}).get("items", [])],
                limit,
            )
            if tracks:
                _cache_set(cache_key, tracks)
                return tracks
        except Exception:
            pass

    # 2. Try iTunes & Deezer fallback across primary + secondary queries.
    candidates = []
    queries = [query] + list(fallback_queries or [])
    for q in queries:
        try:
            candidates.extend(_itunes_search(q, limit=max(limit, 12), country=country))
        except Exception:
            pass
        if len(_dedupe_tracks(candidates, limit)) >= limit:
            break
        try:
            candidates.extend(_deezer_search(q, limit=max(limit, 12)))
        except Exception:
            pass
        if len(_dedupe_tracks(candidates, limit)) >= limit:
            break

    tracks = _dedupe_tracks(candidates, limit)
    if tracks:
        _cache_set(cache_key, tracks)
    return tracks


def _fallback_tracks(query, limit=12):
    return _spotify_tracks(query, limit=limit)


def _curated_tracks(language: str, emotion: str):
    items = CURATED_FALLBACK_SONGS.get((language, emotion), [])
    return [
        {
            "name": name,
            "artist": artist,
            "url": "https://open.spotify.com/search/" + quote(f"{name} {artist}"),
            "album_art": "",
            "preview_url": None,
        }
        for name, artist in items
    ]


def _normalize_language(raw: str) -> str:
    val = (raw or "").strip().lower()
    for lang in SUPPORTED_LANGUAGES:
        if val == lang.lower():
            return lang
    return ""


def _detect_language_in_text(text: str) -> str:
    low = text.lower()
    for lang in SUPPORTED_LANGUAGES:
        if re.search(rf"\b{lang.lower()}\b", low):
            return lang
    if "tollywood" in low:
        return "Telugu"
    if "bollywood" in low:
        return "Hindi"
    return ""


def _allowed(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def _error(message, status=400):
    return jsonify({"error": message}), status


@app.route("/")
def home():
    return send_from_directory(ROOT, "index.html")


@app.route("/manifest.json")
def manifest():
    resp = send_from_directory(
        ROOT / "static", "manifest.json", mimetype="application/manifest+json"
    )
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.route("/sw.js")
def service_worker():
    resp = send_from_directory(
        ROOT / "static", "sw.js", mimetype="application/javascript"
    )
    resp.headers["Service-Worker-Allowed"] = "/"
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.route("/apple-touch-icon.png")
@app.route("/favicon.ico")
def app_icon():
    return send_from_directory(
        ROOT / "static" / "icons", "apple-touch-icon.png", mimetype="image/png"
    )


@app.route("/health")
def health():
    configured = bool(
        os.getenv("SPOTIPY_CLIENT_ID")
        and os.getenv("SPOTIPY_CLIENT_SECRET")
    )
    return jsonify({
        "ok": True,
        "spotify_configured": configured,
        "tensorflow_available": _tensorflow_available(),
        "onnx_emotion_available": FERPLUS_PATH.exists(),
        "celebrity_model_available": CELEB_MODEL_PATH.exists() and YUNET_PATH.exists() and SFACE_PATH.exists(),
        "celebrity_classes": len(_load_class_indices()) if CELEB_MODEL_PATH.exists() or (ROOT / "class_indices.npy").exists() else 0,
    })


@app.route("/celebrities")
def list_celebrities():
    labels = _load_class_indices()
    items = [
        {"key": k, "name": _display_celebrity_name(k)}
        for k in sorted(labels.keys())
    ]
    return jsonify({"celebrities": items, "count": len(items)})


def _tensorflow_available():
    try:
        import tensorflow  # noqa: F401
    except ImportError:
        return False
    return True


@app.route("/predict", methods=["POST"])
def predict_celebrity():
    file = request.files.get("file") or request.files.get("image")
    if file is None or not file.filename:
        return _error("Choose an image first.")
    if not _allowed(file.filename):
        return _error("Use a PNG, JPG, JPEG, WEBP, or BMP image.")
    try:
        raw_image = _decode_uploaded_image(file)
        result = _predict_celebrity_sface(raw_image)
        if result is not None:
            return jsonify(result)
        hero_key, confidence = _predict_from_array(raw_image)
        return jsonify({
            "hero_key": hero_key,
            "hero": _display_celebrity_name(hero_key),
            "confidence": float(confidence),
            "top_matches": [
                {
                    "hero_key": hero_key,
                    "hero": _display_celebrity_name(hero_key),
                    "confidence": round(float(confidence), 4),
                }
            ],
            "model": "keras-mobilenetv2",
        })
    except ValueError as exc:
        return _error(str(exc), 400)
    except Exception as exc:
        return _error(f"Image recognition failed: {exc}", 500)


@app.route("/detect_emotion", methods=["POST"])
def detect_emotion():
    file = request.files.get("image") or request.files.get("file")
    if file is None:
        return _error("No image was received.")
    try:
        import cv2

        frame = _decode_uploaded_image(file)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Detect face using YuNet (preferred) with Haar fallback
        faces = _detect_faces_yunet(frame)
        face_detected = False
        if faces is not None and len(faces) > 0:
            row = faces[0]
            x, y, width, height = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            padding = int(max(width, height) * 0.15)
            x0 = max(0, x - padding)
            y0 = max(0, y - padding)
            x1 = min(gray.shape[1], x + width + padding)
            y1 = min(gray.shape[0], y + height + padding)
            crop = gray[y0:y1, x0:x1]
            face_detected = crop.size > 0
        else:
            cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            detected = cascade.detectMultiScale(gray, 1.08, 4, minSize=(40, 40))
            if len(detected) == 0:
                detected = cascade.detectMultiScale(gray, 1.05, 3, minSize=(30, 30))
            if len(detected) > 0:
                x, y, width, height = max(detected, key=lambda r: r[2] * r[3])
                padding = int(max(width, height) * 0.15)
                x0 = max(0, x - padding)
                y0 = max(0, y - padding)
                x1 = min(gray.shape[1], x + width + padding)
                y1 = min(gray.shape[0], y + height + padding)
                crop = gray[y0:y1, x0:x1]
                face_detected = crop.size > 0
            else:
                crop = gray

        if crop is None or crop.size == 0:
            crop = gray

        # 2. Prefer Microsoft FER+ ONNX model (much more accurate across all 7 emotions)
        if FERPLUS_PATH.exists():
            emotion, confidence, scores = _predict_emotion_ferplus(crop)
            return jsonify({
                "emotion": emotion,
                "confidence": float(confidence),
                "scores": scores,
                "face_detected": face_detected,
                "model": "ferplus-onnx",
            })

        # Fallback to Keras model if ONNX file is unavailable
        emotion, confidence = _predict_emotion(crop)
        return jsonify({
            "emotion": emotion,
            "confidence": float(confidence),
            "scores": {emotion: round(float(confidence), 4)},
            "face_detected": face_detected,
            "model": "keras-cnn",
        })
    except ValueError as exc:
        return _error(str(exc), 400)
    except Exception as exc:
        return _error(f"Emotion detection failed: {exc}", 500)


@app.route("/recommend_songs", methods=["POST"])
def recommend_by_emotion():
    data = request.get_json(silent=True) or {}
    raw_emotion = str(data.get("emotion", "")).strip()
    emotion = EMOTION_LABELS.get(raw_emotion.lower(), raw_emotion.title())
    language = _normalize_language(str(data.get("language", ""))) or str(data.get("language", "")).strip()
    if not emotion or not language:
        return _error("Emotion and language are required.")
    try:
        lang_map = EMOTION_LANGUAGE_QUERIES.get(language, {})
        query_list = lang_map.get(emotion, [f"{emotion} {language} hit songs"])
        primary = query_list[0]
        extras = query_list[1:] + [f"{emotion} {language} songs"]
        country = COUNTRY_FOR_LANGUAGE.get(language, "IN")
        tracks = _spotify_tracks(primary, limit=12, country=country, fallback_queries=extras)
        if not tracks:
            tracks = _curated_tracks(language, emotion)
        if not tracks:
            return _error("No songs found for that mood and language.", 404)
        return jsonify({
            "tracks": tracks,
            "title": f"{emotion} {language} top hits",
            "language": language,
            "emotion": emotion,
        })
    except Exception as exc:
        return _error(str(exc), 503)


@app.route("/recommend_song", methods=["POST"])
def recommend_by_keyword():
    data = request.get_json(silent=True) or {}
    raw_keyword = str(data.get("keyword", "")).strip()
    if not raw_keyword:
        return _error("Enter a celebrity, mood, or song keyword.")

    # Normalize underscores from celebrity keys like "Allu_Arjun"
    hero_key = raw_keyword if raw_keyword in CELEBRITY_DISPLAY else raw_keyword.replace(" ", "_")
    is_known_hero = hero_key in CELEBRITY_DISPLAY
    clean_keyword = _display_celebrity_name(hero_key) if is_known_hero else raw_keyword.replace("_", " ").strip()

    explicit_lang = _detect_language_in_text(clean_keyword)
    requested_lang = _normalize_language(str(data.get("language", "")))
    effective_lang = explicit_lang or requested_lang

    try:
        if is_known_hero:
            hints = CELEBRITY_QUERY_HINTS.get(hero_key, [])
            if effective_lang in ("Hindi", "English"):
                primary = f"{clean_keyword} {effective_lang} songs"
                fallbacks = [f"{clean_keyword} top hit songs"] + hints
            else:
                # Default to blockbuster Telugu hits for Tollywood stars
                primary = hints[0] if hints else f"{clean_keyword} Telugu hit songs"
                fallbacks = hints[1:] + [f"{clean_keyword} Telugu songs", f"{clean_keyword} songs"]
            country = COUNTRY_FOR_LANGUAGE.get(effective_lang or "Telugu", "IN")
            title = (
                f"{clean_keyword} {effective_lang} top hits"
                if effective_lang in ("Hindi", "English")
                else f"{clean_keyword} top hit songs"
            )
        elif explicit_lang:
            # User explicitly specified a language in text/voice; do not append a conflicting one.
            primary = clean_keyword
            fallbacks = [f"{clean_keyword} hit songs"]
            country = COUNTRY_FOR_LANGUAGE.get(explicit_lang, "IN")
            title = f"Top hits for {clean_keyword}"
        elif requested_lang:
            primary = f"{clean_keyword} {requested_lang} songs"
            fallbacks = [f"{clean_keyword} {requested_lang} hits", clean_keyword]
            country = COUNTRY_FOR_LANGUAGE.get(requested_lang, "IN")
            title = f"{clean_keyword} ({requested_lang})"
        else:
            primary = clean_keyword
            fallbacks = [f"{clean_keyword} songs"]
            country = "IN"
            title = f"Songs related to {clean_keyword}"

        tracks = _spotify_tracks(primary, limit=12, country=country, fallback_queries=fallbacks)
        if not tracks:
            return _error("No songs found for that search.", 404)
        return jsonify({
            "tracks": tracks,
            "title": title,
            "language": effective_lang or requested_lang,
        })
    except Exception as exc:
        return _error(str(exc), 503)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
