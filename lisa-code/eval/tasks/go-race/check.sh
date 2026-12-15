set -e
export GOFLAGS=-mod=mod GOTOOLCHAIN=local
cp "$1/hidden/hidden_test.go" .
go test -race -count=3 ./...
