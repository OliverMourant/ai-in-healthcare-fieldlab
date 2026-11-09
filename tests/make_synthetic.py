"""Synthetic RSNA-like and CQ500-like DICOM data for the notebook tests (tests/smoke_test.py).

CQ500 is written like the team's Kaggle copy: reads.csv at the top, the scans as uncompressed tar
archives (*.tardata) holding one zip per scan (CQ500-CT-<n>.zipdata); one zip is broken (CT-13), one
lists a file twice (CT-12), and two have no usable series: only post-contrast (CT-7, as the real
CQ500-CT-336) and only head and neck (CT-9, as the real CQ500-CT-6).
"""
import io
import sys
import tarfile
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

rng = np.random.default_rng(0)
SUB = ["epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]


def write_dcm(path, hu, patient_id, study_uid, series_uid, z, intercept=-1024.0, bits_stored=16,
              pixel_repr=0, wc="40", ww="80", desc="CT", thickness=5.0, multi=False):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.PatientID = patient_id
    ds.PatientName = patient_id
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.SeriesDescription = desc
    ds.SliceThickness = thickness
    ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
    ds.Modality = "CT"
    ds.ImagePositionPatient = [-125.0, -125.0, float(z)]
    ds.RescaleSlope = 1
    ds.RescaleIntercept = intercept
    raw = np.round(hu - intercept)
    if bits_stored == 12 and pixel_repr == 0 and intercept > -100:
        # mimic the RSNA quirk: values stored shifted
        raw = np.round(hu)
        raw[raw < 0] += 4096
    raw = np.clip(raw, 0, 65535).astype(np.uint16)
    ds.Rows, ds.Columns = raw.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = bits_stored
    ds.HighBit = bits_stored - 1
    ds.PixelRepresentation = pixel_repr
    ds.PixelSpacing = [0.49, 0.49]
    if multi:
        ds.WindowCenter = [wc, wc]
        ds.WindowWidth = [ww, ww]
    else:
        ds.WindowCenter = wc
        ds.WindowWidth = ww
    ds.PixelData = raw.tobytes()
    ds.save_as(path if hasattr(path, "write") else str(path), enforce_file_format=True)
    return ds.SOPInstanceUID


def head(size=128, bleed=None):
    yy, xx = np.mgrid[:size, :size]
    c = size / 2
    r = np.sqrt((yy - c) ** 2 + (xx - c) ** 2)
    hu = np.full((size, size), -1000.0)
    hu[r < size * 0.45] = 1000  # skull
    hu[r < size * 0.40] = 30 + rng.normal(0, 4, (size, size))[r < size * 0.40]  # brain
    if bleed is not None:
        bx, by, br = bleed
        hu[np.sqrt((yy - by) ** 2 + (xx - bx) ** 2) < br] = 75
    return hu


def make_rsna(root: Path, n_patients=150):
    img_dir = root / "stage_2_train"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    saved = []
    idx = 0
    for p in range(n_patients):
        pid = f"ID_p{p:05d}"
        n_ex = 2 if p % 7 == 0 else 1
        for e in range(n_ex):
            study = generate_uid()
            series = generate_uid()
            n = int(rng.integers(20, 31))
            positive = rng.random() < 0.45
            subs = set()
            if positive:
                subs = set(rng.choice(SUB, size=int(rng.integers(1, 3)), replace=False))
                if p % 5 == 0:
                    subs.add("epidural")
            start = int(rng.integers(3, 10))
            length = int(rng.integers(3, 10))
            fmt = p % 3
            for s in range(n):
                image_id = f"ID_{idx:09x}"
                idx += 1
                pos = positive and start <= s < start + length
                lab = {k: int(pos and k in subs) for k in SUB}
                lab["any"] = int(any(lab.values()))
                hu = head(bleed=(40 + 10 * SUB.index(min(subs)) if subs else 40, 50, 8) if pos else None)
                kw = {}
                if s == 0 and p == 3:
                    hu = np.pad(hu, ((5, 5), (20, 20)), constant_values=-1000)
                if p % 11 == 0:
                    kw = {"intercept": 0.0, "bits_stored": 12, "pixel_repr": 0}
                wc, ww, multi = [("30", "80", False), ("00036", "00080", True), ("00040", "00080", True)][fmt]
                write_dcm(img_dir / f"{image_id}.dcm", hu, pid, study, series, z=s * 5.0 + 0.3 * (s % 2),
                          wc=wc, ww=ww, multi=multi, **kw)
                if p == 1 and e == 0:
                    saved.append((hu, lab))
                for k in ["epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural", "any"]:
                    rows.append({"ID": f"{image_id}_{k}", "Label": lab[k]})
    # the first exam stored again under another patient id (an exact duplicate scan)
    dup_study, dup_series = generate_uid(), generate_uid()
    for s, (hu, lab) in enumerate(saved):
        image_id = f"ID_{idx:09x}"
        idx += 1
        write_dcm(img_dir / f"{image_id}.dcm", hu, "ID_pdup", dup_study, dup_series, z=s * 5.0)
        for k in ["epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural", "any"]:
            rows.append({"ID": f"{image_id}_{k}", "Label": lab[k]})
    # one corrupt file
    (img_dir / f"ID_{idx:09x}.dcm").write_bytes(b"not a dicom")
    for k in ["epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural", "any"]:
        rows.append({"ID": f"ID_{idx:09x}_{k}", "Label": 0})
    df = pd.DataFrame(rows)
    # duplicate rows like the real file
    df = pd.concat([df, df.iloc[:6]], ignore_index=True)
    df.to_csv(root / "stage_2_train.csv", index=False)
    print("rsna slices", idx + 1)


def make_cq500(root: Path, bhx: Path, n=16):
    root.mkdir(parents=True, exist_ok=True)
    reads, boxes = [], []
    archives = [tarfile.open(root / f"cq500_part_a{c}.tardata", "w") for c in "ab"]  # noqa: SIM115 (uncompressed tar, closed below)
    for i in range(n):
        name = f"CQ500-CT-{i}"
        study = generate_uid()
        positive = i % 2 == 0
        row = {"name": name, "Category": "B1"}
        for r in (1, 2, 3):
            for f in ["ICH", "IPH", "IVH", "SDH", "EDH", "SAH"]:
                v = int(positive and (f in ("ICH", "IPH") or (f == "SDH" and i % 4 == 0)))
                if r == 3 and i == 2:
                    v = 0  # disagreement
                row[f"R{r}:{f}"] = v
            row[f"R{r}:ChronicBleed"] = int(positive and i % 4 == 0)  # the readers' chronic-bleed answer, as in reads.csv
        reads.append(row)
        series_list = [("CT PLAIN THIN", 0.625, 60), ("CT 5mm", 5.0, 24), ("CT BONE", 5.0, 24)]
        if i == 5:
            series_list = [("CT PLAIN THIN", 0.625, 60)]
        if i == 7:
            series_list = [("POST CONTRAST", 5.0, 24)]
        if i == 9:
            series_list = [("CT 5mm", 5.0, 64)]  # 315 mm: head and neck
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as scan:
            for desc, th, ns in series_list:
                suid = generate_uid()
                for s in range(ns):
                    pos = positive and ns // 3 <= s < ns // 3 + ns // 4
                    hu = head(bleed=(50, 50, 8) if pos else None)
                    dicom = io.BytesIO()
                    sop = write_dcm(dicom, hu, name, study, suid, z=s * th, desc=desc, thickness=th)
                    member = f"CQ500CT{i} CQ500CT{i}/Unknown Study/{desc}/CT{s:06d}.dcm"
                    scan.writestr(member, dicom.getvalue())
                    if i == 12 and s == 0:  # the same path twice, as in the real CQ500-CT-172
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            scan.writestr(member, dicom.getvalue())
                    if pos:  # BHX-like box around the bleed (centre 50, 50, radius 8), in the slice's own pixels
                        side = float(rng.uniform(12, 22))  # boxes of different sizes, as in the real file
                        boxes.append({"SOPInstanceUID": sop, "SeriesInstanceUID": suid, "StudyInstanceUID": study,
                                      "data": str({"x": 50 - side / 2, "y": 50 - side / 2, "width": side, "height": side}),
                                      "labelName": "Chronic" if i % 4 == 0 else "Intraparenchymal",
                                      "labelType": "handDrawn" if th == 5.0 else "selectedThinSlices"})  # values of the real file
        data = b"not a zip" if i == 13 else buffer.getvalue()  # broken, as the real CQ500-CT-120
        apple = tarfile.TarInfo(f"._{name}.zipdata")  # 120-byte macOS metadata file before each zip, as in the real copy
        apple.size = 120
        archives[i % 2].addfile(apple, io.BytesIO(bytes([0, 5, 22, 7]) + bytes(116)))
        info = tarfile.TarInfo(f"{name}.zipdata")
        info.size = len(data)
        archives[i % 2].addfile(info, io.BytesIO(data))
    for archive in archives:
        archive.close()
    pd.DataFrame(reads).to_csv(root / "reads.csv", index=False)
    bhx.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(boxes).to_csv(bhx / "2_Extrapolation_to_All_Series.csv")  # unnamed index column, as in BHX


if __name__ == "__main__":
    base = Path(sys.argv[1])
    make_rsna(base / "rsna")
    make_cq500(base / "cq500", base / "bhx")
