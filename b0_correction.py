#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Wrapper for B0 field correction
Corrects susceptibility-induced distortions using FSL TOPUP 
(Andersson et al., 2003). This step estimates a field map from 
images with opposite phase-encoding directions and applies it 
to unwarp distorted diffusion volumes.

Reference:
Andersson, J.L.R., Skare, S., & Ashburner, J. (2003). 
How to correct susceptibility distortions in spin-echo echo-planar images: 
application to diffusion tensor imaging. NeuroImage, 20(2), 870–888. 
https://pubmed.ncbi.nlm.nih.gov/14568458/

Authors:
- Mohammad H Abbasi (mabbasi [at] stanford.edu)
- Gustavo Chau (gchau [at] stanford.edu)

Stanford University
Created: 2025
Version: 1.0.0
"""


import config
import sys
import argparse
import os
from config import (
    INPUT_DIR,
    B0_CORRECTION_FOLDER,
    INPUT_SUBDIR,
    B0_CORRECTION,
    NUM_SCANS_PER_SESSION
)
from process_topup import run_topup
from config import setup_fsl_env
from utilities import get_sessions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="B0 field correction (FSL TOPUP) for one subject.")
    parser.add_argument("subject_id", help="Subject ID (subject folder name)")
    subject_id = parser.parse_args().subject_id

    if B0_CORRECTION is None:
        print("configured not to do b0 correction")
        sys.exit(1)
    if B0_CORRECTION not in ['Topup','Fieldmap']:
        print("B0 correction methods not supported")
        sys.exit(1)
    blip_up_patterns = {}
    try:
        blip_up_patterns['dwi'] = config.DWI_FILE_PATTERNS
        blip_up_patterns['bval'] = config.BVAL_FILE_PATTERNS
        blip_up_patterns['bvec'] = config.BVEC_FILE_PATTERNS
        blip_up_patterns['json'] = config.JSON_FILE_PATTERNS
    except:
        print('Missing file pattern information in config')
    assert NUM_SCANS_PER_SESSION == len(blip_up_patterns['dwi'])
    assert NUM_SCANS_PER_SESSION == len(blip_up_patterns['bval'])
    assert NUM_SCANS_PER_SESSION == len(blip_up_patterns['bvec'])
    assert NUM_SCANS_PER_SESSION == len(blip_up_patterns['json'])

    sessions = get_sessions(os.path.join(INPUT_DIR,subject_id))
    print(sessions)
    if not sessions:
        subject_folders = [os.path.join(INPUT_DIR,subject_id,INPUT_SUBDIR)]
    else:
        subject_folders = [os.path.join(INPUT_DIR,subject_id,sess,INPUT_SUBDIR) for sess in sessions]

    if not os.path.exists(B0_CORRECTION_FOLDER):
        os.makedirs(B0_CORRECTION_FOLDER, exist_ok=True)
    if not sessions:
        out_subject_folders = [os.path.join(B0_CORRECTION_FOLDER,subject_id)]
    else:
        out_subject_folders = [os.path.join(B0_CORRECTION_FOLDER,subject_id,sess) for sess in sessions]

    if B0_CORRECTION=='Topup':
        setup_fsl_env()
        
        blip_down_patterns = {}
        try:
            blip_down_patterns['dwi'] = config.REVERSED_DWI_FILE_PATTERNS
            blip_down_patterns['bval'] = config.REVERSED_BVAL_FILE_PATTERNS
            blip_down_patterns['bvec'] = config.REVERSED_BVEC_FILE_PATTERNS
            blip_down_patterns['json'] = config.REVERSED_JSON_FILE_PATTERNS
        except:
            print('Missing file pattern information for reversed polarity in config')
        print(blip_up_patterns)
        print(blip_down_patterns)
        for subject_folder, out_subject_folder in zip(subject_folders, out_subject_folders):
            print(subject_folder)
            print(out_subject_folder)
            os.makedirs(out_subject_folder, exist_ok=True)
            run_topup(subject_folder, out_subject_folder, blip_up_patterns, blip_down_patterns)
    elif B0_CORRECTION=='Fieldmap':
        # Not implemented yet
        pass
