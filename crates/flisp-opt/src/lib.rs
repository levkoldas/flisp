pub mod cps;
pub mod inline;
pub mod lower;
pub mod monomorph;
pub mod passes;
pub mod peval;

pub use cps::lower_continuations;
pub use inline::inline_ssa_module;
pub use lower::lower_to_ssa;
pub use monomorph::{MonomorphReport, monomorphize_module};
pub use passes::{OptConfig, OptReport, optimize_ssa_module, optimize_ssa_with_origins};
mod reflect;
pub use peval::{PevalReport, partial_eval_module};

use flisp_common::{OriginTable, SymbolInterner};
use flisp_ir::{SsaModule, TypedModule};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Optimization {
    #[default]
    Full,
    None,
}

impl Optimization {
    /// Lower an already checked and specialized module. The unoptimized path
    /// still performs mandatory lowering and native instruction selection.
    pub fn lower(
        self,
        module: &mut TypedModule,
        symbols: &mut SymbolInterner,
    ) -> (SsaModule, PevalReport, OptReport) {
        self.lower_with_origins(module, symbols, None)
    }

    /// Lower with inline call-site provenance for native debugging.
    pub fn lower_debug(
        self,
        module: &mut TypedModule,
        symbols: &mut SymbolInterner,
        origins: &mut OriginTable,
    ) -> (SsaModule, PevalReport, OptReport) {
        self.lower_with_origins(module, symbols, Some(origins))
    }

    fn lower_with_origins(
        self,
        module: &mut TypedModule,
        symbols: &mut SymbolInterner,
        origins: Option<&mut OriginTable>,
    ) -> (SsaModule, PevalReport, OptReport) {
        let peval = if self == Self::Full {
            partial_eval_module(module, symbols, 128)
        } else {
            PevalReport::default()
        };
        let mut ssa = lower_to_ssa(module, symbols);
        let opt = if self == Self::Full {
            passes::optimize_ssa_with_origins(&mut ssa, &OptConfig::default(), origins)
        } else {
            OptReport::default()
        };
        (ssa, peval, opt)
    }
}
