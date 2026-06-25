#!/bin/bash
CASES=(001 002 004 005 006 009)
CT_DIR=/workspace/activeNAF/data/CTs
LAB_DIR=/workspace/activeNAF/data/labels
OUT_DIR=/workspace/activeNAF/data/pickles
CONFIG=./abdomen_tumor.yaml

for c in "${CASES[@]}"; do
    echo "=========== Processing CHUP-$c ==========="
    python generateData_nii.py --ctPath $CT_DIR/CHUP-${c}_0000.nii.gz --labelPath $LAB_DIR/CHUP-${c}.nii.gz --configPath $CONFIG --outputName $c --outputFolder $OUT_DIR
done
echo "=========== ALL DONE ==========="
