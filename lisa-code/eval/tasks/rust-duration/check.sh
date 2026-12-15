set -e
mkdir -p tests && cp "$1/hidden/hidden.rs" tests/hidden.rs
cargo test --offline -q 2>&1 | tail -20
cargo test --offline -q
grep -q "#\[test\]" src/lib.rs
