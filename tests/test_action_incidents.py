import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import app


class ActionIncidentPersistenceTests(unittest.TestCase):
    def test_save_fallback_incident_writes_snapshot_clip_and_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            original_dir = app.ACTION_INCIDENT_DIR
            app.ACTION_INCIDENT_DIR = temp_dir
            try:
                frames = []
                for idx in range(6):
                    frame = np.full((64, 64, 3), idx * 25, dtype=np.uint8)
                    frames.append((1000.0 + idx * 0.1, frame))

                incident = app.save_fallback_incident(
                    frame_buffer=frames,
                    fall_frame=frames[-1][1],
                    detected_action="Fall Down",
                    confidence=0.91,
                    reason="lying after fall for 10s",
                    now=1000.5,
                )

                self.assertEqual(incident["Label"], "Fall-back detected: dementia person")
                self.assertEqual(incident["Action"], "Fall Down")
                self.assertEqual(incident["Confidence"], "0.91")
                self.assertIn("lying after fall", incident["Reason"])

                snapshot_path = Path(incident["SnapshotPath"])
                clip_path = Path(incident["ClipPath"])
                metadata_path = Path(incident["MetadataPath"])

                self.assertTrue(snapshot_path.exists())
                self.assertGreater(snapshot_path.stat().st_size, 0)
                self.assertTrue(clip_path.exists())
                self.assertGreater(clip_path.stat().st_size, 0)
                self.assertTrue(metadata_path.exists())

                saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                self.assertEqual(saved_metadata["label"], "Fall-back detected: dementia person")
                self.assertEqual(saved_metadata["detected_action"], "Fall Down")
                self.assertAlmostEqual(saved_metadata["confidence"], 0.91)
                self.assertEqual(Path(saved_metadata["snapshot_path"]), snapshot_path)
                self.assertEqual(Path(saved_metadata["clip_path"]), clip_path)
            finally:
                app.ACTION_INCIDENT_DIR = original_dir


if __name__ == "__main__":
    unittest.main()
