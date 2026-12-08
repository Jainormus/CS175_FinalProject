"""Packs the code Colab needs (exp2 and exp3 Python files, no results) into exp3_colab_bundle.zip.
Run from the project root:  .venv/Scripts/python.exe exp3/make_colab_bundle.py"""
import glob, zipfile

files = sorted(glob.glob("exp2/*.py") + glob.glob("exp3/*.py") + ["exp3/README.md"])
with zipfile.ZipFile("exp3_colab_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in files: z.write(f)
print("wrote exp3_colab_bundle.zip:", len(files), "files")
