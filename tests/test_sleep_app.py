import tempfile
import unittest
from unittest.mock import patch

from sleep_classifier.app import create_app
from sleep_classifier.contract import FEATURES


class SleepApp(unittest.TestCase):
    def test_unavailable_model_and_bad_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            client = create_app(directory).test_client()
            self.assertFalse(client.get("/status").json["ready"])
            self.assertEqual(client.post("/predict", json=[]).status_code, 400)
            self.assertEqual(client.post("/predict", json={}).status_code, 400)
            self.assertEqual(client.post("/predict", json=dict.fromkeys(FEATURES, 1)).status_code, 503)

    def test_loaded_bundle_is_used_for_prediction(self):
        with patch("sleep_classifier.app.load_bundle", return_value=(1, 2, 3)), patch("sleep_classifier.app.predict", return_value={"label": "None"}) as predictor:
            client = create_app().test_client()
            self.assertTrue(client.get("/status").json["ready"])
            values = dict.fromkeys(FEATURES, 1)
            self.assertEqual(client.post("/predict", json=values).json["label"], "None")
            predictor.assert_called_once_with(values, 1, 2, 3)
