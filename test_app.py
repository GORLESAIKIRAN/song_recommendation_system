import io
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import app

ROOT = Path(__file__).resolve().parent


class RagaAppTests(unittest.TestCase):
    def test_face_candidate_extraction_returns_at_least_one_region(self):
        image = np.zeros((240, 240, 3), dtype=np.uint8)
        regions = app._extract_face_candidates_from_array(image)
        self.assertGreaterEqual(len(regions), 1)

    def test_label_lookup_builds_index_map(self):
        lookup = app._build_label_lookup({"Akhil": 0, "Nani": 1})
        self.assertEqual(lookup[0], "Akhil")
        self.assertEqual(lookup[1], "Nani")

    def test_emotion_labels_match_model_output_order(self):
        self.assertEqual(
            app.CANONICAL_EMOTION_LABELS,
            (
                "Angry", "Disgust", "Fearful", "Happy", "Neutral", "Sad",
                "Surprise",
            ),
        )

    def test_ferplus_returns_only_supported_emotions(self):
        self.assertNotIn("Contempt", app.FERPLUS_LABELS)
        self.assertEqual(len(app.FERPLUS_LABELS), 8)
        self.assertTrue(set(app.FERPLUS_LABELS).issubset(set(app.CANONICAL_EMOTION_LABELS)))

    def test_ferplus_onnx_returns_canonical_emotion_and_scores(self):
        sample = np.full((120, 120), 128, dtype=np.uint8)
        emotion, confidence, scores = app._predict_emotion_ferplus(sample)
        self.assertIn(emotion, app.CANONICAL_EMOTION_LABELS)
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)
        self.assertEqual(set(scores.keys()), set(app.CANONICAL_EMOTION_LABELS))
        self.assertAlmostEqual(sum(scores.values()), 1.0, delta=0.02)

    def test_emotion_prediction_uses_trained_keras_model(self):
        class FakeModel:
            output_shape = (None, 7)

            def predict(self, values, verbose=0):
                self.values = values
                result = np.zeros((1, 7), dtype=np.float32)
                result[0, 3] = 1.0
                return result

        fake_model = FakeModel()
        original = app._emotion_model
        app._emotion_model = fake_model
        try:
            emotion, confidence = app._predict_emotion(
                np.full((80, 80), 255, dtype=np.uint8)
            )
        finally:
            app._emotion_model = original
        self.assertEqual(emotion, "Happy")
        self.assertEqual(confidence, 1.0)
        self.assertEqual(float(fake_model.values.max()), 255.0)

    def test_health_and_celebrities_endpoints(self):
        with app.app.test_client() as client:
            health = client.get("/health")
            celebs = client.get("/celebrities")
        self.assertEqual(health.status_code, 200)
        data = health.get_json()
        self.assertTrue(data["ok"])
        self.assertIn("spotify_configured", data)
        self.assertIn("onnx_emotion_available", data)
        self.assertIn("celebrity_model_available", data)
        self.assertEqual(celebs.status_code, 200)
        self.assertEqual(celebs.get_json()["count"], 27)

    def test_static_card_images_served(self):
        with app.app.test_client() as client:
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            for name in ("image%201.jpg", "image%202.jpg", "image%203.jpeg", "image.jpeg"):
                resp = client.get(f"/static/images/{name}")
                self.assertEqual(resp.status_code, 200, f"Missing static image: {name}")

    def test_pwa_manifest_service_worker_and_icons_served(self):
        with app.app.test_client() as client:
            manifest = client.get("/manifest.json")
            self.assertEqual(manifest.status_code, 200)
            mdata = manifest.get_json()
            self.assertEqual(mdata["display"], "standalone")
            self.assertGreaterEqual(len(mdata["icons"]), 3)
            sw = client.get("/sw.js")
            self.assertEqual(sw.status_code, 200)
            self.assertEqual(sw.headers.get("Service-Worker-Allowed"), "/")
            for path in (
                "/apple-touch-icon.png",
                "/favicon.ico",
                "/static/icons/icon-192.png",
                "/static/icons/icon-512.png",
                "/static/icons/icon-maskable-512.png",
            ):
                resp = client.get(path)
                self.assertEqual(resp.status_code, 200, f"Missing PWA asset: {path}")

    def test_all_27_celebrities_have_display_and_hints(self):
        dataset_dirs = sorted(
            d.name for d in (ROOT / "dataset").iterdir() if d.is_dir()
        )
        self.assertEqual(len(dataset_dirs), 27)
        for key in dataset_dirs:
            self.assertIn(key, app.CELEBRITY_DISPLAY)
            self.assertIn(key, app.CELEBRITY_QUERY_HINTS)
            self.assertNotIn("_", app.CELEBRITY_DISPLAY[key])

    def test_all_emotions_and_languages_have_queries_and_fallbacks(self):
        for lang in app.SUPPORTED_LANGUAGES:
            self.assertIn(lang, app.EMOTION_LANGUAGE_QUERIES)
            for emo in app.CANONICAL_EMOTION_LABELS:
                self.assertTrue(app.EMOTION_LANGUAGE_QUERIES[lang].get(emo))
                self.assertTrue(app.CURATED_FALLBACK_SONGS.get((lang, emo)))

    def test_keyword_search_normalizes_celebrity_and_language(self):
        fake_tracks = [{"name": "Song 1", "artist": "Artist", "url": "https://open.spotify.com", "album_art": "", "preview_url": None}]
        with patch.object(app, "_spotify_tracks", return_value=fake_tracks) as mock_search:
            with app.app.test_client() as client:
                r1 = client.post("/recommend_song", json={"keyword": "Allu_Arjun", "language": "Telugu"})
                r2 = client.post("/recommend_song", json={"keyword": "happy Hindi songs", "language": "Telugu"})
                r3 = client.post("/recommend_song", json={"keyword": "Prabhas", "language": "Hindi"})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.get_json()["title"], "Allu Arjun top hit songs")
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.get_json()["language"], "Hindi")
        self.assertEqual(r3.status_code, 200)
        self.assertEqual(r3.get_json()["title"], "Prabhas Hindi top hits")
        self.assertEqual(mock_search.call_count, 3)

    def test_recommend_songs_validates_and_normalizes_emotion(self):
        with app.app.test_client() as client:
            bad = client.post("/recommend_songs", json={"emotion": "", "language": "Telugu"})
            self.assertEqual(bad.status_code, 400)
        with patch.object(app, "_spotify_tracks", return_value=[]):
            with app.app.test_client() as client:
                res = client.post("/recommend_songs", json={"emotion": "surprised", "language": "Hindi"})
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["emotion"], "Surprise")
        self.assertGreaterEqual(len(body["tracks"]), 5)

    def test_detect_emotion_endpoint_accepts_file_and_image_fields(self):
        # Use a real celebrity face image from dataset for realistic pipeline check
        img_path = next((ROOT / "dataset" / "Allu_Arjun").glob("*.jpg"))
        raw = img_path.read_bytes()
        with app.app.test_client() as client:
            r1 = client.post("/detect_emotion", data={"image": (io.BytesIO(raw), "test.jpg")}, content_type="multipart/form-data")
            r2 = client.post("/detect_emotion", data={"file": (io.BytesIO(raw), "test.jpg")}, content_type="multipart/form-data")
        for r in (r1, r2):
            self.assertEqual(r.status_code, 200)
            payload = r.get_json()
            self.assertIn(payload["emotion"], app.CANONICAL_EMOTION_LABELS)
            self.assertIn("scores", payload)
            self.assertEqual(payload["model"], "ferplus-onnx")

    def test_predict_endpoint_rejects_bad_extension(self):
        with app.app.test_client() as client:
            r = client.post("/predict", data={"file": (io.BytesIO(b"abc"), "note.txt")}, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 400)

    def test_predict_endpoint_returns_top_matches_when_trained(self):
        if not app.CELEB_MODEL_PATH.exists():
            self.skipTest("celebrity_classifier.npz not yet trained")
        img_path = next((ROOT / "dataset" / "Mahesh_Babu").glob("*.jpg"))
        raw = img_path.read_bytes()
        with app.app.test_client() as client:
            r = client.post("/predict", data={"file": (io.BytesIO(raw), "face.jpg")}, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 200)
        payload = r.get_json()
        self.assertIn("hero", payload)
        self.assertIn("hero_key", payload)
        self.assertIn("top_matches", payload)
        self.assertEqual(len(payload["top_matches"]), 3)
        self.assertNotIn("img_path", payload)


if __name__ == "__main__":
    unittest.main()
