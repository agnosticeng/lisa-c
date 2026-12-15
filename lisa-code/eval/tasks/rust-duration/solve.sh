python3 - <<'PY'
s = open("src/lib.rs").read()
s = s.replace('''    fn from_str(_s: &str) -> Result<Self, Self::Err> {
        todo!()
    }''', '''    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let t: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        if t.is_empty() { return Err(ParseError::Empty); }
        let mut total: u128 = 0;
        let mut rest = t.as_str();
        while !rest.is_empty() {
            let n = rest.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(rest.len());
            let num = &rest[..n];
            let v: f64 = num.parse().map_err(|_| ParseError::BadNumber(num.to_string()))?;
            rest = &rest[n..];
            let unit = rest.chars().next().ok_or(ParseError::BadUnit(String::new()))?;
            let mul: f64 = match unit { 'd' => 86400.0, 'h' => 3600.0, 'm' => 60.0, 's' => 1.0, _ => return Err(ParseError::BadUnit(unit.to_string())) };
            rest = &rest[unit.len_utf8()..];
            let secs = v * mul;
            if secs >= 1.8446744073709552e19 { return Err(ParseError::Overflow); }
            total += secs as u128;
            if total > u64::MAX as u128 { return Err(ParseError::Overflow); }
        }
        Ok(Duration(total as u64))
    }''')
s = s.replace('''    fn fmt(&self, _f: &mut fmt::Formatter) -> fmt::Result {
        todo!()
    }''', '''    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if self.0 == 0 { return write!(f, "0s"); }
        let mut r = self.0;
        for (u, n) in [('d', 86400u64), ('h', 3600), ('m', 60), ('s', 1)] {
            if r >= n { write!(f, "{}{}", r / n, u)?; r %= n; }
        }
        Ok(())
    }''')
s += '''
#[cfg(test)]
mod tests { use super::*; #[test] fn t() { assert_eq!("1h".parse::<Duration>(), Ok(Duration(3600))); } }
'''
open("src/lib.rs", "w").write(s)
PY
