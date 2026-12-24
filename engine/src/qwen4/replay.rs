//! The recurrent layers' state in one copy a run: a checking run writes the state its last
//! position leaves (k::delta_relay_once) where it wrote a copy for each of its positions, and
//! saves each position's k̂, v, β and decay; where the run was refused a draft, its kept positions
//! are walked again from the copy the run started from, which no position of the run wrote over,
//! into the copy the next run starts from (k::delta_replay), the one the run wrote its last
//! position's state in. So the delta rule's state is held in two copies, the one a run starts
//! from and the other (k::ring), where it was held in one a position a pass may check. The
//! convolution's window keeps a copy a position (k::RING): a position's window is three rows, its
//! state 128 rows of 128 a head.

use super::*;

/// The replay's kernel, its bindings (the params, a layer's saved inputs and its state) for each
/// linear-attention layer in order, and its workgroups, a value head each.
pub(super) struct Replay {
    pub(super) kernel: usize,
    pub(super) binds: Vec<wgpu::BindGroup>,
    pub(super) params: Buffer,
    pub(super) groups: u32,
}

impl Qwen4 {
    /// After a checking run of `count` positions from `self.ring` kept `kept` of them: where it
    /// kept fewer than all, every linear-attention layer's state after the kept positions, from the
    /// copy the run started from into the other, which k::ring names for the next run, before that
    /// run reads it. Nothing with every position's copy (KEYHOLE_REPLAY=0, `Replay` not made) or
    /// where the run kept every position: then false. Into `enc`, whose commands go to the GPU before that run's.
    pub(super) fn replay(&self, enc: &mut wgpu::CommandEncoder, count: usize, kept: usize) -> bool {
        let Some(replay) = self.replay.as_ref().filter(|_| kept < count) else {
            return false;
        };
        let from = self.ring / self.copies; // the delta rule's copy, of two (k::ring)
        self.gpu.queue.write_buffer(&replay.params, 0, &k::run(0, kept, from ^ 1, from));
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipes[replay.kernel]);
        for bind in &replay.binds {
            pass.set_bind_group(0, bind, &[]);
            pass.dispatch_workgroups(replay.groups, 1, 1);
        }
        true
    }
}
