@echo off
echo Pulling NSFW-first chat models (16GB VRAM recommended)...
ollama pull richardyoung/qwen3-14b-abliterated:Q5_K_M
ollama pull richardyoung/qwen3-14b-abliterated:Q4_K_M
echo.
echo config.yaml defaults to Q5_K_M. For faster replies after both are pulled, set:
echo   model: richardyoung/qwen3-14b-abliterated:Q4_K_M
echo.
echo Done.
pause
