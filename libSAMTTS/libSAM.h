#ifndef SAM_H
#define SAM_H

typedef void (*SampleCallback)(signed short sample);


void initTTS(SampleCallback cb);
void SetInput(unsigned char *_input);
void SetSpeed(unsigned char _speed);
void SetPitch(unsigned char _pitch);
void SetMouth(unsigned char _mouth);
void SetThroat(unsigned char _throat);
void EnableSingmode(unsigned char yes);
int speakText(const char* str);
int say(const char* str);

int SAMMain();
char* GetBuffer();
int GetBufferLength();


#endif
