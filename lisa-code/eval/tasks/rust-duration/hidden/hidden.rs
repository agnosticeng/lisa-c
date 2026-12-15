use dur::{Duration, ParseError};
#[test] fn parse() {
    assert_eq!("1h30m".parse::<Duration>(), Ok(Duration(5400)));
    assert_eq!("45s".parse::<Duration>(), Ok(Duration(45)));
    assert_eq!("2d 4h".parse::<Duration>(), Ok(Duration(187200)));
    assert_eq!("1.5h".parse::<Duration>(), Ok(Duration(5400)));
    assert_eq!("0.5s".parse::<Duration>(), Ok(Duration(0)));
    assert_eq!("1m 1m".parse::<Duration>(), Ok(Duration(120)));
}
#[test] fn errors() {
    assert_eq!("".parse::<Duration>(), Err(ParseError::Empty));
    assert!(matches!("1x".parse::<Duration>(), Err(ParseError::BadUnit(_))));
    assert!(matches!("12".parse::<Duration>(), Err(ParseError::BadUnit(_))));
    assert!(matches!("h".parse::<Duration>(), Err(ParseError::BadNumber(_))));
    assert!(matches!("1..2h".parse::<Duration>(), Err(ParseError::BadNumber(_))));
    assert_eq!("99999999999999999999d".parse::<Duration>(), Err(ParseError::Overflow));
    assert_eq!("213503982334602d".parse::<Duration>(), Err(ParseError::Overflow));
}
#[test] fn display() {
    assert_eq!(Duration(5400).to_string(), "1h30m");
    assert_eq!(Duration(0).to_string(), "0s");
    assert_eq!(Duration(90061).to_string(), "1d1h1m1s");
    assert_eq!(Duration(86400).to_string(), "1d");
    for s in [1u64, 59, 3600, 3661, 123456] { assert_eq!(Duration(s).to_string().parse::<Duration>(), Ok(Duration(s))); }
}
