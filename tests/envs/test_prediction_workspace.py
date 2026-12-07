import unittest
from unittest.mock import Mock, patch
from DexGrasp.envs.dexonomy.physics.eval_workspace import EvalWorkspace


class Workspace(unittest.TestCase):
    def test_prediction_opt_in_reuses_only_exact_key_and_resets(self):
        build=Mock(side_effect=lambda:object());reset=Mock()
        with patch.dict('os.environ',DEXONOMY_DATA_REUSE='0'):
            cache=EvalWorkspace('tabletop',reuse=True)
            first=cache.acquire(('scene',64,'slide'),build,reset)
            self.assertIs(cache.acquire(('scene',64,'slide'),build,reset),first)
            reset.assert_called_once_with(first)
            self.assertIsNot(cache.acquire(('scene',64,'fc'),build,reset),first)
            self.assertEqual(cache.stats['workspace_builds'],2)
            cache.release();self.assertIsNone(cache.value)

    def test_existing_environment_control_and_failed_reset(self):
        with patch.dict('os.environ',DEXONOMY_DATA_REUSE='0'):
            cache=EvalWorkspace('legacy')
            self.assertIsNot(cache.acquire('key',object,lambda v:None),
                             cache.acquire('key',object,lambda v:None))
        cache=EvalWorkspace('prediction',reuse=True)
        cache.acquire('key',object,lambda v:None)
        with self.assertRaises(RuntimeError):cache.acquire('key',object,Mock(side_effect=RuntimeError('reset')))
        self.assertIsNone(cache.value)


if __name__=='__main__':unittest.main()
