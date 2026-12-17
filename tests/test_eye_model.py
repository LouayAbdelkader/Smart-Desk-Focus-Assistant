"""Focused, synthetic tests; these do not require the dataset or a GPU."""
import tempfile
import unittest
from pathlib import Path
import torch
from PIL import Image
from models.eye_classification.custom_cnn import CustomEyeCNN
from training.eye_data import CLASS_TO_IDX, preprocess_image


class EyeModelTests(unittest.TestCase):
    def test_architecture_forward_and_dimensions(self):
        model=CustomEyeCNN(); x=torch.randn(2,3,64,64); self.assertEqual(tuple(model(x).shape),(2,2))
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_mapping_and_preprocessing(self):
        self.assertEqual(CLASS_TO_IDX,{"Closed_Eyes":0,"Open_Eyes":1})
        x=preprocess_image(Image.new('L',(23,31),127)); self.assertEqual(tuple(x.shape),(3,64,64)); self.assertTrue(torch.isfinite(x).all())

    def test_checkpoint_loading_and_prediction(self):
        from src.eye_classifier import EyeClassifier
        model=CustomEyeCNN()
        with tempfile.TemporaryDirectory() as tmp:
            ck=Path(tmp)/'model.pth'; image=Path(tmp)/'eye.png'
            torch.save({'model_state_dict':model.state_dict(),'image_size':64,'mean':[.5]*3,'std':[.5]*3},ck)
            Image.new('L',(30,22),128).save(image)
            result=EyeClassifier(ck,device='cpu').predict(image)
            self.assertIn(result['class'],('Closed_Eyes','Open_Eyes')); self.assertGreaterEqual(result['confidence'],0); self.assertLessEqual(result['confidence'],1)

if __name__=='__main__': unittest.main()
