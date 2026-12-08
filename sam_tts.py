import ctypes
import sounddevice as sd
import queue
import numpy as np
import os
import time
import subprocess

# Load the shared library
LIB_PATH = os.path.join(os.path.dirname(__file__), 'libSAMTTS', 'libSAM.so')
sam_lib = None

try:
    sam_lib = ctypes.CDLL(LIB_PATH)
except OSError as e:
    print(f"Could not load shared library at {LIB_PATH}: {e}")
    sam_lib = None
if sam_lib is None:
    print("Will try to build the library for you...")
    try:
        if os.path.isdir(os.path.join(os.path.dirname(__file__), 'libSAMTTS')):
            subprocess.run(['make'], shell=True, cwd=os.path.join(os.path.dirname(__file__), 'libSAMTTS'), check=True )
            sam_lib = ctypes.CDLL(LIB_PATH)
    except Exception as e:
        print(f"Could not build or load the library, TTS is not available. The error was \n```\n{e}\n```" )

# Define the callback type: void (*SampleCallback)(signed short sample)
SAMPLE_CALLBACK_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_short)

class SamAudio:
    def __init__(self):
        self.sample_rate = 44100
        self.queue = queue.Queue(maxsize=int(self.sample_rate * 0.5))
        self.stream = None
        self._callback_func = None # Keep reference to prevent GC
        self.last_bite = 0

    def Init(self):
        """Initializes the audio stream and the C library."""
        if sam_lib is None:
            print("The TTS library is not avaliable, you will hear nothing from the speeking tools")
            return

        # 1. Define the Python function that C will call
        def c_callback(sample):
            self.EatSample(sample)

        # 2. Wrap it in the C-compatible type
        self._callback_func = SAMPLE_CALLBACK_TYPE(c_callback)

        # 3. Register the callback with the C library
        # void initTTS(SampleCallback cb);
        sam_lib.initTTS(self._callback_func)

        # 4. Initialize the sounddevice stream
        try:
            self.stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                #dtype='float32',
                dtype='int16',
                callback=self._sd_callback
            )
            self.stream.start()
            time.sleep(0.5)
            #self.speak_text("Aw-dio. syztem. initialized. . C. Lie-braary. leankd... Ready 2 maake some noise!")
        except Exception as e:
            print(f"Failed to initialize sounddevice: {e}")

    def _sd_callback(self, outdata, frames, time_info, status):
        """Internal callback to feed the sound card from the queue."""


        # givashit, shut the fuck up
        #if status:
        #    print(f"Audio status warning: {status}")
        
        data = np.zeros(frames, dtype='int16')
        for i in range(frames):
            try:
                sample = self.queue.get_nowait()
                # Convert signed short (-32768 to 32767) to float32 (-1.0 to 1.0)
                data[i] = sample #/ 32768.0
            except queue.Empty:
                data[i] = 0 #0.0
                break
        outdata[:] = data.reshape(-1, 1)

    def EatSample(self, sample):
        """Consumes a sample from the C library and queues it for playback."""
        # Ensure it's a signed short
        if sam_lib is None:
            # silence...
            return
        val = max(-32768, min(32767, int(sample)))
        m = (val - self.last_bite) / 7
        self.queue.put(self.last_bite + m)
        self.queue.put(self.last_bite + m*2)
        self.queue.put(self.last_bite + m*3)
        self.queue.put(self.last_bite + m*4)
        self.queue.put(self.last_bite + m*5)
        self.queue.put(self.last_bite + m*6)
        self.queue.put(val)
        self.last_bite = val

    def ShutDown(self):
        """Stops and closes the audio stream."""
        if self.stream:
            self.stream.stop()
            self.stream.close()
            print("Audio system shut down.")

    # --- C Library Wrappers ---

    def set_speed(self, value):
        # void SetSpeed(unsigned char _speed);
        if sam_lib is None:
            # silence...
            return
        sam_lib.SetSpeed(ctypes.c_ubyte(value))

    def set_pitch(self, value):
        # void SetPitch(unsigned char _pitch);
        if sam_lib is None:
            # silence...
            return
        sam_lib.SetPitch(ctypes.c_ubyte(value))

    def set_mouth(self, value):
        # void SetMouth(unsigned char _mouth);
        if sam_lib is None:
            # silence...
            return
        sam_lib.SetMouth(ctypes.c_ubyte(value))

    def set_throat(self, value):
        # void SetThroat(unsigned char _throat);
        if sam_lib is None:
            # silence...
            return
        sam_lib.SetThroat(ctypes.c_ubyte(value))

    def enable_sing_mode(self, value):
        # void EnableSingmode(unsigned char yes);
        if sam_lib is None:
            # silence...
            return
        sam_lib.EnableSingmode(ctypes.c_ubyte(value))

    def speak_text(self, text):
        # int speakText(const char* str);
        if sam_lib is None:
            # silence...
            return
        rv = sam_lib.speakText(text.encode('latin-1'))
        while not self.queue.empty():
            time.sleep(0.01)
        return rv

    def say(self, text):
        # int say(const char* str);
        if sam_lib is None:
            # silence...
            return
        rv = sam_lib.say(text.encode('latin-1'))
        while not self.queue.empty():
            time.sleep(0.01)
        return rv
