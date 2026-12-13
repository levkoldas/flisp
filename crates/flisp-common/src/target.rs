use std::fmt;

/// A supported output target. The set excludes invalid architecture/OS combinations.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum TargetTriple {
    LinuxX86_64,
    LinuxAarch64,
    WindowsX86_64,
    Wasm32,
}

impl TargetTriple {
    pub const fn host() -> Self {
        if cfg!(target_arch = "wasm32") {
            Self::Wasm32
        } else if cfg!(target_os = "windows") {
            Self::WindowsX86_64
        } else if cfg!(target_arch = "aarch64") {
            Self::LinuxAarch64
        } else {
            Self::LinuxX86_64
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "x86_64-linux" | "x86_64-unknown-linux-gnu" | "x86_64-pc-linux-gnu" => Self::LinuxX86_64,
            "aarch64-linux" | "aarch64-unknown-linux-gnu" => Self::LinuxAarch64,
            "x86_64-windows" | "x86_64-pc-windows-msvc" | "x86_64-pc-windows-gnu" => Self::WindowsX86_64,
            "wasm32" | "wasm32-unknown-unknown" => Self::Wasm32,
            "host" => Self::host(),
            _ => return None,
        })
    }

    pub const fn is_linux(self) -> bool {
        matches!(self, Self::LinuxX86_64 | Self::LinuxAarch64)
    }

    pub const fn triple_str(self) -> &'static str {
        match self {
            Self::LinuxX86_64 => "x86_64-unknown-linux-gnu",
            Self::LinuxAarch64 => "aarch64-unknown-linux-gnu",
            Self::WindowsX86_64 => "x86_64-pc-windows-msvc",
            Self::Wasm32 => "wasm32-unknown-unknown",
        }
    }

    pub const fn llvm_datalayout(self) -> &'static str {
        match self {
            Self::LinuxX86_64 => "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128",
            Self::LinuxAarch64 => "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128",
            Self::WindowsX86_64 => "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128",
            Self::Wasm32 => "e-m:e-p:32:32-i64:64-i128:128-n32:64-S128",
        }
    }
}

impl fmt::Display for TargetTriple {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.triple_str())
    }
}
