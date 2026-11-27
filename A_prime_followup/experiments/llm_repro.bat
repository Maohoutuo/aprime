@echo off
cd /d "%~dp0..\.."
echo ==========================================
echo LLM 冻结复现：SiliconFlow DeepSeek-V4-Flash
echo ==========================================
py -3.14 aprime\experiments\run_llm_candidates.py --mode llm --provider siliconflow --env-file D:\composition\agentsense\.env --dataset tdrive --scale small --n-workers 20 --theta 0.3 --seeds 1 --out-dir aprime\results\llm_smoke
echo.
echo 完成。结果在 aprime\results\llm_smoke\ 目录下。
pause
