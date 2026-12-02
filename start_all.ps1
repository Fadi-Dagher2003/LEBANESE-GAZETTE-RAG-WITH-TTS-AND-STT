# Starts the voice services (each in its own window and virtual environment),
# then runs the Streamlit RAG app in this window.
#
#   STT  -> http://127.0.0.1:8001   (scrapy\scrape env, Whisper)
#   TTS  -> http://127.0.0.1:8002   (scrapy\chatterbox_env env, Chatterbox)
#   App  -> http://localhost:8501   (deep\p1 env, Streamlit)
#
# Run from anywhere:  powershell -ExecutionPolicy Bypass -File start_all.ps1

$ErrorActionPreference = "Stop"

$Root      = $PSScriptRoot
$SttPython = "C:\Users\GIN515\Desktop\scrapy\scrape\Scripts\python.exe"
$TtsPython = "C:\Users\GIN515\Desktop\scrapy\chatterbox_env\Scripts\python.exe"
$AppPython = Join-Path $Root "p1\Scripts\python.exe"

foreach ($exe in @($SttPython, $TtsPython, $AppPython)) {
    if (-not (Test-Path $exe)) { throw "Python not found: $exe" }
}

Write-Host "Starting speech-to-text service (port 8001)..."
Start-Process -FilePath $SttPython -ArgumentList "`"$Root\voice\stt_server.py`"" -WorkingDirectory $Root

Write-Host "Starting text-to-speech service (port 8002)..."
Start-Process -FilePath $TtsPython -ArgumentList "`"$Root\voice\tts_server.py`"" -WorkingDirectory $Root

Write-Host "Starting Streamlit app (voice models finish loading in ~15-30 s)..."
Set-Location $Root
& $AppPython -m streamlit run app.py
