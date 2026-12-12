"""Batch AdamW update checks at logging boundaries without syncing each counter per step."""
import json
import math

import torch


class UpdateAudit:
    def __init__(self, run_dir, rank, start, window, device):
        self.run_dir = run_dir
        self.rank = rank
        filename = 'update_audit.jsonl' if rank == 0 else f'update_audit.rank{rank}.jsonl'
        self.log = (run_dir / filename).open('a')
        self.values = torch.empty((window, 3), device=device, dtype=torch.float32)
        self.counter = None
        self.previous = start

    def record(self, index, optimizer, norm, loss):
        if self.counter is None:
            self.counter = next(slot['step'] for slot in optimizer.state.values() if 'step' in slot)
        self.values[index].copy_(torch.stack((norm.detach(), self.counter, loss.detach())))

    def publish(self, count, step, optimizer, failure=None):
        values = self.values[:count].cpu().tolist()
        skipped = []
        for update, (grad, counter, loss) in enumerate(values, step-count+1):
            applied = counter == self.previous + 1
            self._write(update, grad, loss, int(counter), applied)
            if not applied or counter != update:
                skipped.append(update)
            self.previous = int(counter)
        if failure is not None:
            self._write(failure['step'], failure['grad_norm'], failure['loss'], self.previous, False)
        self.log.flush()
        if failure is not None:
            return
        counters = torch.stack([slot['step'] for slot in optimizer.state.values() if 'step' in slot])
        low, high = torch.aminmax(counters)
        observed = [int(low), int(high)]
        if skipped or observed != [step, step]:
            report = dict(step=skipped[0] if skipped else step, observed_parameter_step_range=observed,
                          skipped_updates=skipped, rank=self.rank)
            name = 'numerical_failure.json' if not self.rank else f'numerical_failure.rank{self.rank}.json'
            (self.run_dir / name).write_text(json.dumps(report, indent=2)+'\n')
            raise FloatingPointError(f'inconsistent optimizer updates at {step}')
        peak = max(range(count), key=lambda i: values[i][0])
        return dict(grad_norm_peak_step=step-count+1+peak, applied_optimizer_updates=count,
                    parameter_step_range=observed)

    def _write(self, step, grad, loss, counter, applied):
        record = dict(step=step, grad_norm_pre_clip=grad if math.isfinite(grad) else str(grad),
                      local_loss=loss if math.isfinite(loss) else str(loss),
                      optimizer_counter=counter, optimizer_step_applied=applied, expected_counter=step)
        self.log.write(json.dumps(record, allow_nan=False)+'\n')

    def close(self):
        self.log.close()
