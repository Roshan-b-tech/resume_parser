import sys
from pathlib import Path
from uvicorn import run

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

try:
	from dotenv import load_dotenv
	load_dotenv(dotenv_path=HERE.parent / '.env')
except Exception:
	pass

if __name__ == "__main__":
	run("api_server:app", host="0.0.0.0", port=8001, reload=False)


