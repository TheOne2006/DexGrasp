import unittest
from unittest.mock import patch

from DexGrasp.evaluation import tiny_tabletop as tiny


class TinyTabletopTest(unittest.TestCase):
    def test_fixed_failure_with_complete_s_and_only_missing_axis_recovered(self):
        keys = ['good', 'dropped', 'penetrating']
        inputs = [(k, 'scene', [None]*3) for k in keys]
        lifts = {k: dict(status=status) for k, status in zip(keys, ('LIFTED', 'FAILED', 'INVALID'))}
        self.enterContext(patch.object(tiny, 'WarpFactory'))
        self.enterContext(patch.object(tiny, 'clear_device'))
        self.enterContext(patch.object(tiny.quality, 'lift', return_value=(lifts, {'good': dict(backend='gpu')})))
        convert = self.enterContext(patch.object(tiny, 'native_snapshot', return_value=dict(backend='cpu')))

        def fixed(worlds, rows, snapshots, indices, hosts, factory):
            return {(k, tiny.AXIS_ORDER[a]): dict(passes=a != 0) for k,a in worlds}

        cpu_worlds = []
        def ramps(worlds, rows, snapshots, indices, hosts, factory):
            if factory is tiny.NativeBatch:
                cpu_worlds.extend(worlds)
            elif ('good', 4) in worlds:
                raise RuntimeError('CUDA error: out of memory')
            return {(k, tiny.AXIS_ORDER[a]): dict(status='RIGHT_CENSORED', step=1000, load_mg=16., trigger=None, error=None)
                    for k,a in worlds}

        self.enterContext(patch.object(tiny, 'fixed_axes', fixed))
        self.enterContext(patch.object(tiny.quality, 'ramps', ramps))
        measured = []
        result = tiny.evaluate_tabletop(inputs, {}, None, 12, on_measurements=lambda stage, data: measured.append((stage,data)))
        self.assertEqual(measured[0], ("lift", lifts))
        for stage in ("fixed", "ramp"):
            axes = [item["axis"] for kind, data in measured if kind == stage for item in data]
            self.assertCountEqual(axes, tiny.AXIS_ORDER)
        self.assertEqual(cpu_worlds, [('good', 4)])
        convert.assert_called_once()
        self.assertFalse(result['good']['fixed']['passes'])
        self.assertEqual(result['good']['ramp']['score'], 16.)
        for key in keys[1:]:
            self.assertFalse(result[key]['fixed']['passes'])
            self.assertIsNone(result[key]['ramp']['score'])
            self.assertEqual(result[key]['ramp']['directions'], {})


        def unrecoverable_axis(worlds, rows, snapshots, indices, hosts, factory):
            if factory is tiny.NativeBatch:
                raise FloatingPointError('non-finite simulation')
            return ramps(worlds, rows, snapshots, indices, hosts, factory)

        with patch.object(tiny.quality, 'ramps', unrecoverable_axis):
            unresolved = tiny.evaluate_tabletop(inputs, {}, None, 12)['good']
        self.assertIsNone(unresolved['ramp']['score'])
        self.assertEqual(unresolved['ramp']['directions']['+Z']['status'], 'UNKNOWN')
        self.assertFalse(unresolved['fixed']['passes'])
