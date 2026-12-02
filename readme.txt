
When changing data
1- Replace PDF
2- Edit PDF_PATH and COLLECTION_NAME in config.py
3- Run python ingest.py

When changing data configuration chunk size, overlap, embeding model
2- Edit PDF_PATH and COLLECTION_NAME in config.py
3- Run: python ingest.py

Restart: streamlit run app.py

Voice (speech-to-text + text-to-speech)
- Start everything:  powershell -ExecutionPolicy Bypass -File start_all.ps1
  (opens STT and TTS in their own windows, then runs the Streamlit app)
- STT: voice\stt_server.py  runs in C:\Users\GIN515\Desktop\scrapy\scrape          (port 8001)
- TTS: voice\tts_server.py  runs in C:\Users\GIN515\Desktop\scrapy\chatterbox_env  (port 8002)
- The app still works without them (text only); the sidebar shows their status.
- Cloned voice: melissa.wav in the project folder (only the first ~10 s of clean
  speech matter). Set TTS_REFERENCE_AUDIO to a different .wav to change it.