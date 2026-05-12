@echo off
echo ============================================================
echo  SignVerify — Starting AI Cheque Signature Verification
echo ============================================================
echo.

@REM :: Install dependencies if needed
@REM pip install -r requirements.txt

echo Starting FastAPI server on http://localhost:5000
echo Swagger UI available at http://localhost:5000/docs
echo Press Ctrl+C to stop.
echo.

python app.py
