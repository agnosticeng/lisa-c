set -e
export ASAN_OPTIONS=abort_on_error=1 UBSAN_OPTIONS=halt_on_error=1
# macOS ASan has no leak detection: the system leaks tool checks for leaks
cc -g -O1 -Wall -fsanitize=address,undefined -fno-omit-frame-pointer -o t1 sb.c test.c && ./t1
cc -g -O1 -Wall -fsanitize=address,undefined -fno-omit-frame-pointer -I. -o t2 sb.c "$1/hidden/stress.c" && ./t2
cc -g -O0 -o t3 sb.c test.c && MallocStackLogging=1 leaks --atExit -- ./t3 > leaks.txt 2>&1 || { cat leaks.txt; exit 1; }
cc -g -O0 -I. -o t4 sb.c "$1/hidden/stress.c" && MallocStackLogging=1 leaks --atExit -- ./t4 > leaks.txt 2>&1 || { cat leaks.txt; exit 1; }
