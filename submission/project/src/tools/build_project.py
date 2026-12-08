"""Assembles submission/project/ and zips it as submission/project.zip (run from the repository root).

1. Copies the code written for the project into project/src/ (experiment 1 notebook as .py and output-free .ipynb,
   the exp2 and exp3 packages, and these build tools).
2. Rebuilds project.ipynb, executes it in place and exports project.html.
3. Checks that README.md mentions every file in project/, that the data files stay under 5 MB, and that no text
   file contains an em dash; then writes project.zip with project/ as its single top-level directory.
"""
import glob, os, shutil, subprocess, sys, time, zipfile
import nbformat

ROOT, PROJ = os.getcwd(), "submission/project"
PY = sys.executable
NBCONVERT = os.path.join(os.path.dirname(PY), "jupyter-nbconvert")


def copy_src():
    src = f"{PROJ}/src"
    for d in ("exp1", "exp2", "exp3", "tools"):
        shutil.rmtree(f"{src}/{d}", ignore_errors=True); os.makedirs(f"{src}/{d}")
    nb = nbformat.read("curriculum_mazes.ipynb", as_version=4)
    for c in nb.cells:
        if c.cell_type == "code": c.outputs, c.execution_count = [], None
    nb.metadata["kernelspec"] = dict(name="python3", display_name="Python 3", language="python")
    nbformat.write(nb, f"{src}/exp1/curriculum_mazes.ipynb")
    subprocess.run([NBCONVERT, "--to", "script", f"{src}/exp1/curriculum_mazes.ipynb", "--output", "curriculum_mazes"],
                   check=True, capture_output=True)
    open(f"{src}/exp2/__init__.py", "w").close()
    for f in glob.glob("exp2/*.py") + ["exp2/README.md"]: shutil.copy(f, f"{src}/exp2/")
    for f in glob.glob("exp3/*.py") + ["exp3/README.md", "exp3/run_parallel.sh", "exp3/colab_worker.ipynb"]:
        shutil.copy(f, f"{src}/exp3/")
    for f in glob.glob("submission/tools/*.py"): shutil.copy(f, f"{src}/tools/")


def build_notebook():
    subprocess.run([PY, "submission/tools/make_notebook.py"], check=True)
    t = time.time()
    subprocess.run([NBCONVERT, "--to", "notebook", "--execute", "--inplace", "project.ipynb"], cwd=PROJ, check=True,
                   capture_output=True)
    print(f"notebook executed in {time.time() - t:.1f} s (including kernel start)")
    subprocess.run([NBCONVERT, "--to", "html", "project.ipynb"], cwd=PROJ, check=True, capture_output=True)


def project_files():
    out = []
    for dp, dn, fn in os.walk(PROJ):
        dn[:] = [d for d in dn if d not in ("__pycache__", ".ipynb_checkpoints")]
        out += [os.path.relpath(os.path.join(dp, f), PROJ).replace("\\", "/") for f in fn]
    return sorted(out)


def check(files):
    readme = open(f"{PROJ}/README.md", encoding="utf-8").read()
    missing = [f for f in files if f != "README.md" and f"`{f}`" not in readme]
    assert not missing, f"README.md does not describe: {missing}"
    data_mb = sum(os.path.getsize(f"{PROJ}/{f}") for f in files if f.startswith("data/")) / 1e6
    assert data_mb <= 5, f"data is {data_mb:.2f} MB"
    for f in files:
        if f.endswith((".py", ".md", ".ipynb", ".html", ".sh", ".csv", ".json")):
            assert chr(0x2014) not in open(f"{PROJ}/{f}", encoding="utf-8").read(), f"em dash in {f}"
    print(f"{len(files)} files, data {data_mb:.2f} MB, README complete, no em dashes")


def make_zip(files):
    with zipfile.ZipFile("submission/project.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in files: z.write(f"{PROJ}/{f}", f"project/{f}")
    print(f"submission/project.zip: {os.path.getsize('submission/project.zip') / 1e6:.1f} MB")


if __name__ == "__main__":
    copy_src(); build_notebook()
    files = project_files(); check(files); make_zip(files)
