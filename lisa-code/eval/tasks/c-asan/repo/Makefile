test: sb.c test.c sb.h
	cc -g -O1 -Wall -fsanitize=address,undefined -fno-omit-frame-pointer -o test sb.c test.c
	./test
