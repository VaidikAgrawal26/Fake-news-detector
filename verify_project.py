import unittest
import os
import pandas as pd
from model_trainer import train_model
from data_loader import load_data

class TestFakeNewsDetector(unittest.TestCase):
    def test_files_exist(self):
        """Check if essential files exist."""
        required_files = ['news.csv', 'data_loader.py', 'model_trainer.py', 'app.py']
        for f in required_files:
            self.assertTrue(os.path.exists(f), f"File {f} missing")

    def test_data_loading(self):
        """Test if data loads correctly."""
        df = load_data()
        self.assertIsNotNone(df)
        self.assertIn('text', df.columns)
        self.assertIn('label', df.columns)
        self.assertGreater(len(df), 0)

    def test_model_artifacts(self):
        """Check if model artifacts are created."""
        if not os.path.exists('model.pkl'):
            train_model()
        self.assertTrue(os.path.exists('model.pkl'))
        self.assertTrue(os.path.exists('vectorizer.pkl'))

if __name__ == '__main__':
    unittest.main()
