import unittest
import torch
from DexGrasp.evaluation.tiny_gpu import latent_pool
from DexGrasp.inference.likelihood import integrate

class LatentPoolTests(unittest.TestCase):
    def test_frozen_sequence_and_global_rng_unchanged(self):
        seeds=[11,1234,9876,56789];before=torch.get_rng_state().clone()
        noise,probe=latent_pool(seeds);expected_noise=[];expected_probe=[]
        for seed in seeds:
            for candidate in range(100):
                rng=torch.Generator().manual_seed(seed+candidate)
                x=torch.randn((3,21,3),generator=rng);expected_noise.append(x)
                expected_probe.append((torch.randint(0,2,x.shape,generator=rng)*2-1).float())
        torch.testing.assert_close(noise,torch.stack(expected_noise),rtol=0,atol=0)
        torch.testing.assert_close(probe,torch.stack(expected_probe),rtol=0,atol=0)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertEqual(noise.shape,(400,3,21,3))

    def test_twenty_step_cnf_grouping_preserves_independent_conditions(self):
        x,p=latent_pool([11,1234,9876,56789])
        weights=torch.tensor([.1,.2,.3,.4]).repeat_interleave(100).reshape(-1,1,1,1)
        grouped=integrate(lambda y,t:y*weights+1,x,p,20)
        sequential=[]
        for i in range(4):
            sequential.append(integrate(lambda y,t:y*float((i+1)/10)+1,x[i*100:(i+1)*100],p[i*100:(i+1)*100],20))
        for col in range(3):
            torch.testing.assert_close(grouped[col],torch.cat([z[col] for z in sequential]),rtol=1e-6,atol=2e-5)

if __name__=='__main__':unittest.main()
