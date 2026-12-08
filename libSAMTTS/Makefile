AR=ar
CC=gcc
CFLAGS+= -Wall -O2 -fPIC

OBJS=createtransitions.o debug.o processframes.o reciter.o render.o sam.o

all: clean libSAM.so

clean: 
	rm -f *.so *.o *~

libSAM.a: $(OBJS)
	$(AR) rcs $@ $(OBJS)

libSAM.so: $(OBJS)
	$(CC) -shared -o $@ $(OBJS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@
