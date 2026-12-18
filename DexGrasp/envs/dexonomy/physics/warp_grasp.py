"""Capture one 20 ms Sharpa feedback update, separate from physical substeps.

One controller instance owns a batch's mutable state and is reset on rebinding.
References, clock and lengths are device buffers retained for the graph lifetime.
The physics graph continues to run alone during force tests and terminal holds.
"""
import warp as wp

from .fc_execution import capture_graph, launch_graph
from .warp_stability_kernels import advance_clock, prepare_round


class GraspGraph:
    def __init__(self, packed, data, lengths, *, tracks=None, clock=None):
        from DexGrasp.envs.closed_loop.gpu import Controller

        self.controller = Controller(packed, data)
        self.lengths = lengths
        self.tracks = tracks
        self.owns_clock = clock is None
        self.clock = wp.zeros(1, dtype=int) if self.owns_clock else clock
        self.reset(packed)

        def submit():
            if tracks is not None:
                wp.launch(prepare_round, lengths.shape[0], inputs=[
                    self.clock, lengths, *tracks, data.ctrl, data.mocap_pos, data.mocap_quat])
            self.controller.step(self.clock, lengths)
            # Mixed FC advances its shared clock after checking each physics round.
            if self.owns_clock:
                wp.launch(advance_clock, 1, inputs=[self.clock])

        self.graph = capture_graph(submit)

    def reset(self, packed):
        if self.owns_clock:
            self.clock.zero_()
        self.controller.reset(packed)

    def launch(self):
        launch_graph(self.graph)

    def check(self):
        return self.controller.check()
