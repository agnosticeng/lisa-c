//! Human durations like "1h30m", "45s", "2d 4h", "1.5h".

use std::fmt;
use std::str::FromStr;

/// A duration in whole seconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Duration(pub u64);

#[derive(Debug, PartialEq, Eq)]
pub enum ParseError {
    Empty,
    BadNumber(String),
    BadUnit(String),
    Overflow,
}

impl FromStr for Duration {
    type Err = ParseError;
    /// Parses one or more <number><unit> parts, optionally separated by spaces. Units: d, h, m, s.
    /// A number may have a fractional part ("1.5h" is 5400 s); the total is rounded down to whole seconds.
    fn from_str(_s: &str) -> Result<Self, Self::Err> {
        todo!()
    }
}

impl fmt::Display for Duration {
    /// The shortest form with units in order d, h, m, s and no zero parts: 5400 s is "1h30m", 0 is "0s".
    fn fmt(&self, _f: &mut fmt::Formatter) -> fmt::Result {
        todo!()
    }
}
