from pathlib import Path
from collections import Counter, defaultdict
import re

root = Path("../../3D/RICORD/dataset").resolve()

required = {}
for split in ("train", "val", "test"):
    list_file = root / "lists" / f"RICORD_{split}.txt"
    for line in list_file.read_text().splitlines():
        if not line.strip():
            continue
        filename = line.split()[0]
        required[filename] = None

series_index = defaultdict(list)

for group in ("1A", "1B"):
    dicom_root = root / f"RICORD_DICOM_{group}"
    for folder in dicom_root.rglob("*"):
        if not folder.is_dir():
            continue
        if not any(folder.glob("*.dcm")):
            continue

        patient_folder = folder.parent.parent.name
        patient_id = patient_folder.replace(
            f"MIDRC-RICORD-{group}-", ""
        )
        if group == "1A":
            import SimpleITK as sitk
            dicom_files = list(folder.glob("*.dcm"))
            reader = sitk.ImageFileReader()
            reader.SetFileName(str(dicom_files[0]))
            reader.ReadImageInformation()

            if not reader.HasMetaDataKey("0008|0020"):
                continue

            raw_date = reader.GetMetaData("0008|0020").strip()
            if not re.fullmatch(r"\d{8}", raw_date):
                continue

            date = f"{raw_date[4:6]}-{raw_date[6:8]}-{raw_date[:4]}"
            series_id = folder.name.rsplit(".", 1)[-1][-5:].lstrip(".")
        else:
            study_folder = folder.parent.name
            date_match = re.match(r"(\d{2}-\d{2}-\d{4})-", study_folder)
            if not date_match:
                continue

            date = date_match.group(1)
            series_name = folder.name
            series_id = series_name.rsplit("-", 1)[-1].lstrip(".")

        key = (group, patient_id, date, series_id)
        series_index[key].append(folder)

results = Counter()
matched_folders = {}
metadata_results = Counter()

for filename in sorted(required):
    parts = Path(filename).parts
    group = parts[1].split("-")[-1]
    name = parts[-1]

    match = re.match(
        r"ID(.+?)_date(\d{2}-\d{2}-\d{4})_(.+)\.nii\.gz$",
        name
    )
    if not match:
        print("INVALID FILENAME:", filename)
        results["invalid"] += 1
        continue

    patient_id, date, series_name = match.groups()
    series_id = series_name.rsplit("-", 1)[-1].split(".")[-1]
    key = (group, patient_id, date, series_id)

    candidates = series_index.get(key, [])

    if len(candidates) == 1:
        results["matched"] += 1
        matched_folders[filename] = candidates[0]
    elif len(candidates) == 0:
        print("MISSING:", filename)
        results["missing"] += 1
    else:
        print("AMBIGUOUS:", filename, len(candidates))
        results["ambiguous"] += 1

print("\nVALIDATION SUMMARY")
print("Required volumes:", len(required))
print("Matched:", results["matched"])
print("Missing:", results["missing"])
print("Ambiguous:", results["ambiguous"])
print("Invalid filenames:", results["invalid"])


# Additional checks on matched DICOM series
import SimpleITK as sitk

folder_usage = Counter(str(p.resolve()) for p in matched_folders.values())

for filename, folder in matched_folders.items():
    if folder_usage[str(folder.resolve())] > 1:
        print("DUPLICATE DIRECTORY:", filename)
        metadata_results["duplicate"] += 1

    try:
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder))
        if not files:
            raise RuntimeError("No readable DICOM slices")

        reader = sitk.ImageFileReader()
        reader.SetFileName(files[0])
        reader.ReadImageInformation()

        modality = (
            reader.GetMetaData("0008|0060").strip()
            if reader.HasMetaDataKey("0008|0060") else ""
        )
        number = (
            reader.GetMetaData("0020|0011").strip()
            if reader.HasMetaDataKey("0020|0011") else ""
        )
        description = (
            reader.GetMetaData("0008|103e").strip()
            if reader.HasMetaDataKey("0008|103e") else ""
        )

        expected_series = Path(filename).name.split("_date", 1)[-1]
        expected_series = expected_series.split("_", 1)[-1]
        expected_number = expected_series.split(".", 1)[0]

        if modality != "CT":
            print("NON-CT:", filename, modality)
            metadata_results["non_ct"] += 1

        if number != expected_number:
            print("SERIES NUMBER MISMATCH:", filename, number)
            metadata_results["number_mismatch"] += 1

        if len(files) < 10:
            print("SHORT SERIES:", filename, len(files))
            metadata_results["short"] += 1

        if not description:
            print("MISSING DESCRIPTION:", filename)
            metadata_results["missing_description"] += 1

        metadata_results["readable"] += 1

    except Exception as exc:
        print("METADATA ERROR:", filename, str(exc))
        metadata_results["error"] += 1

print("\\nMETADATA VALIDATION SUMMARY")
print("Matched directories:", len(matched_folders))
print("Readable series:", metadata_results["readable"])
print("Duplicate assignments:", metadata_results["duplicate"])
print("Non-CT series:", metadata_results["non_ct"])
print("Series number mismatches:", metadata_results["number_mismatch"])
print("Short series (<10 slices):", metadata_results["short"])
print("Missing descriptions:", metadata_results["missing_description"])
print("Metadata errors:", metadata_results["error"])
