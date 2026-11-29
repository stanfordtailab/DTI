# Python stages of the DTI pipeline (DTI fitting with DIPY, QC, HTML reports).
# FSL, CUDA and Slurm are not included; see the "Container" section of the README.
FROM python:3.12.3-slim-bookworm

WORKDIR /opt/dti

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY *.py ./

CMD ["python", "run_dtifit_dipy.py", "--help"]
