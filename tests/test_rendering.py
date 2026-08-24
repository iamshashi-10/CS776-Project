import torch
import unittest
import sys
import os

# Add root project dir to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.rendering import DifferentiableRenderer

class TestDifferentiableRenderer(unittest.TestCase):
    def setUp(self):
        self.B = 2
        self.C = 3
        self.H = 64
        self.W = 64
        self.device = torch.device("cpu") # Test on CPU for reliability
        self.renderer = DifferentiableRenderer().to(self.device)

    def generate_mock_inputs(self, requires_grad=False):
        # Albedo [B, 3, H, W] in [0, 1]
        albedo = torch.rand((self.B, 3, self.H, self.W), device=self.device, requires_grad=requires_grad)
        
        # Normals [B, 3, H, W], normalized
        normals = torch.randn((self.B, 3, self.H, self.W), device=self.device)
        normals = torch.nn.functional.normalize(normals, p=2, dim=1)
        if requires_grad:
            normals.requires_grad = True
            
        # Specular Intensity [B, 1, H, W] in [0, 1]
        spec_int = torch.rand((self.B, 1, self.H, self.W), device=self.device, requires_grad=requires_grad)
        
        # Roughness [B, 1, H, W] in [0.01, 1.0]
        roughness = torch.rand((self.B, 1, self.H, self.W), device=self.device) * 0.99 + 0.01
        if requires_grad:
            roughness.requires_grad = True
            
        # SH Coeffs [B, 27]
        sh_coeffs = torch.randn((self.B, 27), device=self.device, requires_grad=requires_grad)
        
        return albedo, normals, spec_int, roughness, sh_coeffs

    def test_forward_pass_shapes(self):
        albedo, normals, spec_int, roughness, sh_coeffs = self.generate_mock_inputs()
        out = self.renderer(albedo, normals, spec_int, roughness, sh_coeffs)
        
        self.assertEqual(out.shape, (self.B, 3, self.H, self.W))
        # Ensure values are within standard image bounds
        self.assertTrue(torch.all(out >= 0.0))
        self.assertTrue(torch.all(out <= 1.0))

    def test_autograd_gradients(self):
        albedo, normals, spec_int, roughness, sh_coeffs = self.generate_mock_inputs(requires_grad=True)
        
        out = self.renderer(albedo, normals, spec_int, roughness, sh_coeffs)
        
        # Create a dummy loss equal to the mean of the output (simulating L1 loss vs target)
        loss = out.mean()
        loss.backward()
        
        # Ensure gradients propagated backwards
        self.assertIsNotNone(albedo.grad)
        self.assertIsNotNone(normals.grad)
        self.assertIsNotNone(spec_int.grad)
        self.assertIsNotNone(roughness.grad)
        self.assertIsNotNone(sh_coeffs.grad)
        
        # Ensure no gradients are all zeros
        self.assertTrue(torch.any(albedo.grad != 0.0))
        self.assertTrue(torch.any(sh_coeffs.grad != 0.0))

if __name__ == "__main__":
    unittest.main()
