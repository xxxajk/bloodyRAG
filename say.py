import sam_tts

SAM = sam_tts.SamAudio()
SAM.Init()
SAM.enable_sing_mode(1)
SAM.speak_text("There is no place like")
SAM.speak_text(" 127 point 0 point 0 point 1, I mean local host.")

