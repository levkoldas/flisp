use std::fmt;

macro_rules! def_id {
    ($name:ident, $prefix:literal) => {
        #[derive(Copy, Clone, Eq, PartialEq, Hash, Ord, PartialOrd, Default)]
        pub struct $name(pub u32);

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, concat!($prefix, "{}"), self.0)
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, concat!($prefix, "{}"), self.0)
            }
        }
    };
}

def_id!(BindingId, "b");
def_id!(ModuleId, "m");
def_id!(TypeId, "T");
def_id!(TypeVarId, "?t");
def_id!(RegionId, "'r");
def_id!(FuncId, "f");
def_id!(BlockId, "bb");
def_id!(ValueId, "v");
def_id!(DescId, "D");
def_id!(ConstId, "c");
def_id!(ProtocolId, "P");
