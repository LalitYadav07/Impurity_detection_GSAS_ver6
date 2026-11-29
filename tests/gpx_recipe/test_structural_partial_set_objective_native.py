"""Numerical regressions for the legacy any-compatible training objective."""
import math
import unittest

try:
    import torch
except ImportError:
    torch = None

from gpx_recipe.preparation.structural_compatible_objective import partial_set_terms


@unittest.skipIf(torch is None, 'PyTorch is required for numerical objective tests')
class PartialSetObjectiveTests(unittest.TestCase):
    def test_ordinary_scores_and_gradients_preserve_objective(self):
        original=torch.tensor([[1.,-2.,3.],[.5,2.,-1.]],dtype=torch.float64,requires_grad=True)
        tested=original.detach().clone().requires_grad_()
        allowed=torch.tensor([[True,False,True],[False,True,False]])
        expected=torch.logsumexp(original,1)-torch.logsumexp(original.masked_fill(~allowed,-torch.inf),1)
        actual=partial_set_terms(tested,allowed)
        torch.testing.assert_close(actual,expected,rtol=1e-13,atol=1e-14)
        expected.sum().backward();actual.sum().backward()
        torch.testing.assert_close(tested.grad,original.grad,rtol=1e-13,atol=1e-14)

    def test_huge_equal_scores_do_not_erase_nonzero_loss(self):
        allowed=torch.tensor([[True,False,False]])
        for dtype,value in ((torch.float32,1e20),(torch.float64,1e300)):
            logits=torch.full((1,3),value,dtype=dtype,requires_grad=True)
            loss=partial_set_terms(logits,allowed)
            self.assertAlmostEqual(loss.item(),math.log(3),places=12)
            loss.sum().backward()
            torch.testing.assert_close(logits.grad,torch.tensor([[-2/3,1/3,1/3]],dtype=dtype))

    def test_float32_extremes_use_finite_wide_accumulation(self):
        logits=torch.tensor([[3e38,-3e38]],dtype=torch.float32,requires_grad=True)
        loss=partial_set_terms(logits,torch.tensor([[False,True]]))
        self.assertTrue(torch.isfinite(loss).all())
        self.assertGreater(loss.item(),5e38)
        loss.sum().backward()
        torch.testing.assert_close(logits.grad,torch.tensor([[1.,-1.]]))

    def test_all_compatible_is_connected_exact_zero(self):
        logits=torch.tensor([[1e20,1e20]],requires_grad=True)
        loss=partial_set_terms(logits,torch.ones_like(logits,dtype=torch.bool))
        self.assertEqual(loss.item(),0.)
        loss.sum().backward()
        torch.testing.assert_close(logits.grad,torch.zeros_like(logits))

    def test_shift_invariance(self):
        base=torch.tensor([[3.,-4.,1.]],dtype=torch.float64)
        allowed=torch.tensor([[True,False,False]])
        torch.testing.assert_close(partial_set_terms(base,allowed),partial_set_terms(base+1e6,allowed))

    def test_legacy_validation_score_uses_stable_likelihood(self):
        from gpx_recipe.preparation.structural_ranker import _score
        result=_score(torch.full((1,3),1e20),torch.tensor([[True,False,False]]))
        self.assertAlmostEqual(result['loss'],math.log(3),places=12)
        self.assertEqual(result['top5'],1.)

    def test_invalid_inputs_fail_before_reduction(self):
        cases=[(torch.ones(1,2),torch.zeros(1,2,dtype=torch.bool)),
               (torch.tensor([[float('nan'),1.]]),torch.ones(1,2,dtype=torch.bool)),
               (torch.ones(1,2),torch.ones(1,2)),
               (torch.ones(1,2,dtype=torch.int64),torch.ones(1,2,dtype=torch.bool)),
               (torch.ones(0,2),torch.ones(0,2,dtype=torch.bool)),
               (torch.tensor([[1e308,-1e308]],dtype=torch.float64),torch.tensor([[True,False]]))]
        for logits,allowed in cases:
            with self.assertRaises(ValueError):partial_set_terms(logits,allowed)


if __name__=='__main__':unittest.main()
