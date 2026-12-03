"""Download the UCI Adult dataset into data/ (about 600 KB)."""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
out = Path(__file__).resolve().parents[1] / "data"
out.mkdir(exist_ok=True)
with urllib.request.urlopen(URL) as r:
    zipfile.ZipFile(io.BytesIO(r.read())).extractall(out)
print("Downloaded to", out)
