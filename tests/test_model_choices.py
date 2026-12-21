import unittest
import torch
from src.models import build_model

class ModelChoicesTest(unittest.TestCase):
    def test_new_models_forward_and_backward(self):
        torch.set_num_threads(2)
        for name in ('unet_plus_plus', 'nnunet_2d'):
            with self.subTest(architecture=name):
                model, provenance = build_model(torch.device('cpu'), image_size=32, architecture=name)
                output = model(torch.randn(2, 2, 32, 32))
                self.assertEqual(tuple(output.shape), (2, 4, 32, 32))
                output.mean().backward()
                self.assertTrue(any(p.grad is not None for p in model.parameters()))
                self.assertEqual(provenance['architecture'], name)

class DeepLabV3PlusTest(unittest.TestCase):
    def test_cli_selection_and_single_image_training(self):
        from src.config import config_from_args
        torch.set_num_threads(2)
        config = config_from_args(['--architecture', 'deeplabv3_plus'])
        self.assertEqual(config.architecture, 'deeplabv3_plus')
        model, provenance = build_model(torch.device('cpu'), image_size=33,
                                        architecture=config.architecture)
        model.train()
        output = model(torch.randn(1, 2, 33, 35))
        self.assertEqual(tuple(output.shape), (1, 4, 33, 35))
        output.square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        self.assertEqual(provenance['source'], 'src/models/deeplabv3_plus.py')
        self.assertEqual(len(provenance['sha256']), 64)
