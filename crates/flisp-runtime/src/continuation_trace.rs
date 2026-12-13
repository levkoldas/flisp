use crate::allocation_profile::{AllocationSite, SourceProvenance};
use flisp_codegen::{JitModule, SavedRegs};
use flisp_common::OriginId;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ContinuationAction {
    Capture,
    Resume,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ContinuationFrame {
    pub function: String,
    pub source: Option<AllocationSite>,
    pub inlined: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ContinuationTrace {
    pub action: ContinuationAction,
    pub task: u64,
    pub continuation: usize,
    /// Youngest physical or inline frame first, up to the captured delimiter.
    pub frames: Vec<ContinuationFrame>,
}

pub(super) struct StackSnapshot<'a> {
    pub rsp: u64,
    pub registers: SavedRegs,
    pub words: &'a [u64],
    pub len: usize,
}

impl StackSnapshot<'_> {
    pub fn frames(&self, modules: &[Arc<JitModule>], provenance: &SourceProvenance) -> Vec<ContinuationFrame> {
        let mut frames = Vec::new();
        let mut inline = Vec::new();
        let mut rbp = self.registers.frame_ptr();
        let mut ret = self.registers.return_addr();
        while ret != 0 {
            // A saved return address points after CALL. The previous byte is in
            // the call instruction even on a terminal call at the end of a range.
            if let Some((function, origin)) = modules.iter().rev().find_map(|module| module.debug_frame((ret - 1) as usize)) {
                provenance.origins.visit_inline_frames(origin, |_, frame| inline.push(frame));
                let mut origin = origin;
                while let Some(frame) = inline.pop() {
                    frames.push(frame_at(&frame.function, origin, true, provenance));
                    origin = frame.call;
                }
                frames.push(frame_at(function, origin, false, provenance));
            }
            // Follow the conventional [saved RBP, return address] pair only
            // inside the retained stack snapshot. Never dereference an old
            // stack address or walk past a delimiter into the live host stack.
            let Some(offset) = rbp.checked_sub(self.rsp).and_then(|off| usize::try_from(off).ok()) else { break };
            if !offset.is_multiple_of(8) || offset > self.len || self.len - offset < 16 {
                break;
            }
            let word = offset / 8;
            let next = self.words[word];
            if next <= rbp { break; }
            rbp = next;
            ret = self.words[word + 1];
        }
        frames
    }
}

fn frame_at(function: &str, origin: OriginId, inlined: bool, provenance: &SourceProvenance) -> ContinuationFrame {
    ContinuationFrame {
        function: function.to_owned(),
        source: provenance.location(provenance.origins.primary_span(origin)),
        inlined,
    }
}
