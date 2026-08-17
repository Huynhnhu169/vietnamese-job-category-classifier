import os
import subprocess
import sys


def test_console_json_survives_cp1252():
    env = os.environ.copy(); env['PYTHONIOENCODING'] = 'cp1252'
    result = subprocess.run([sys.executable, '-c', "from src.utils import console_json; console_json({'text':'Kỹ sư tiếng Việt'})"], env=env, text=True, encoding='cp1252', errors='replace', capture_output=True)
    assert result.returncode == 0 and 'text' in result.stdout
